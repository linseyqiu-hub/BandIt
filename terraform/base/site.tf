# --- Website ----------------------------------------------------------------
# essay-buddy.me = only files (HTML, JS, CSS, fonts), so it needs no server.
#   S3 keeps the originals. CloudFront sends copies to the visitors.
# It lives in base/, so the page stays online when the server is destroyed.

locals {
  site_names = [var.domain, "www.${var.domain}"]
}

# --- S3: the originals ---
resource "aws_s3_bucket" "site" {
  bucket_prefix = "bandit-site-"
}

# Nobody can open the bucket directly. Only CloudFront may read it (below).
resource "aws_s3_bucket_public_access_block" "site" {
  bucket = aws_s3_bucket.site.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}

# CloudFront signs every request to the bucket ...
resource "aws_cloudfront_origin_access_control" "site" {
  name                              = "bandit-site"
  origin_access_control_origin_type = "s3"
  signing_behavior                  = "always"
  signing_protocol                  = "sigv4"
}

# ... and the bucket accepts only requests signed for OUR distribution.
data "aws_iam_policy_document" "site" {
  statement {
    actions   = ["s3:GetObject"]
    resources = ["${aws_s3_bucket.site.arn}/*"]

    principals {
      type        = "Service"
      identifiers = ["cloudfront.amazonaws.com"]
    }

    condition {
      test     = "StringEquals"
      variable = "AWS:SourceArn"
      values   = [aws_cloudfront_distribution.site.arn]
    }
  }
}

resource "aws_s3_bucket_policy" "site" {
  bucket = aws_s3_bucket.site.id
  policy = data.aws_iam_policy_document.site.json
}

# --- Certificate for HTTPS ---
# CloudFront only takes certificates from us-east-1 (Virginia). Everything else
# stays in Ohio. AWS renews this certificate by itself.
resource "aws_acm_certificate" "site" {
  region                    = "us-east-1"
  domain_name               = var.domain
  subject_alternative_names = ["www.${var.domain}"]
  validation_method         = "DNS"

  lifecycle {
    create_before_destroy = true
  }
}

# AWS asks for a secret line in our DNS. Only the owner of the domain can write
# it, so this proves that the domain is ours. Keep it: renewals need it too.
resource "aws_route53_record" "site_certificate" {
  for_each = {
    for option in aws_acm_certificate.site.domain_validation_options :
    option.domain_name => option
  }

  zone_id = data.aws_route53_zone.main.zone_id
  name    = each.value.resource_record_name
  type    = each.value.resource_record_type
  ttl     = 300
  records = [each.value.resource_record_value]
}

# Creates nothing. It only waits until AWS has seen the lines above.
resource "aws_acm_certificate_validation" "site" {
  region                  = "us-east-1"
  certificate_arn         = aws_acm_certificate.site.arn
  validation_record_fqdns = [for record in aws_route53_record.site_certificate : record.fqdn]
}

# --- CloudFront ---
resource "aws_cloudfront_function" "site" {
  name    = "bandit-site-router"
  runtime = "cloudfront-js-2.0"
  comment = "www to the main name, and page addresses to index.html"
  code    = file("${path.module}/site-router.js")
}

# Rules written by AWS. This one keeps a file as long as the file's own
# Cache-Control note says (frontend/upload.sh writes those notes).
data "aws_cloudfront_cache_policy" "optimized" {
  name = "Managed-CachingOptimized"
}

# Adds safety headers to every answer, for example "only ever use HTTPS".
data "aws_cloudfront_response_headers_policy" "security" {
  name = "Managed-SecurityHeadersPolicy"
}

resource "aws_cloudfront_distribution" "site" {
  enabled         = true
  comment         = "Essay Buddy website"
  aliases         = local.site_names
  is_ipv6_enabled = true
  http_version    = "http2and3"
  price_class     = "PriceClass_All" # all cities: many IELTS learners are in Asia

  origin {
    origin_id                = "s3"
    domain_name              = aws_s3_bucket.site.bucket_regional_domain_name
    origin_access_control_id = aws_cloudfront_origin_access_control.site.id
  }

  default_cache_behavior {
    target_origin_id           = "s3"
    viewer_protocol_policy     = "redirect-to-https"
    allowed_methods            = ["GET", "HEAD"] # reading only
    cached_methods             = ["GET", "HEAD"]
    compress                   = true
    cache_policy_id            = data.aws_cloudfront_cache_policy.optimized.id
    response_headers_policy_id = data.aws_cloudfront_response_headers_policy.security.id

    function_association {
      event_type   = "viewer-request" # before CloudFront looks for a copy
      function_arn = aws_cloudfront_function.site.arn
    }
  }

  viewer_certificate {
    # From the "wait" resource, so the distribution starts after the check.
    acm_certificate_arn      = aws_acm_certificate_validation.site.certificate_arn
    ssl_support_method       = "sni-only"
    minimum_protocol_version = "TLSv1.2_2021"
  }

  restrictions {
    geo_restriction {
      restriction_type = "none"
    }
  }
}

# --- DNS ---
# ALIAS = "give the same answer as CloudFront". Two names, and for each one an
# A line (IPv4 addresses) and an AAAA line (IPv6 addresses): 4 lines.
resource "aws_route53_record" "site" {
  for_each = {
    for pair in setproduct(local.site_names, ["A", "AAAA"]) :
    "${pair[0]} ${pair[1]}" => { name = pair[0], type = pair[1] }
  }

  zone_id = data.aws_route53_zone.main.zone_id
  name    = each.value.name
  type    = each.value.type

  alias {
    name                   = aws_cloudfront_distribution.site.domain_name
    zone_id                = aws_cloudfront_distribution.site.hosted_zone_id
    evaluate_target_health = false
  }
}
