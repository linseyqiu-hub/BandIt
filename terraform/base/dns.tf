# --- DNS --------------------------------------------------------------------
# WHAT: the line "api.essay-buddy.me = our Elastic IP" in Route 53.
# WHY:  it lives in base/, because the Elastic IP never changes. A rebuilt
#       server gets the same IP, so this line stays correct.

# Only reads the zone. Terraform didn't create it, so it can't delete it.
data "aws_route53_zone" "main" {
  name = var.domain
}

resource "aws_route53_record" "api" {
  zone_id = data.aws_route53_zone.main.zone_id
  name    = "api.${var.domain}"
  type    = "A" # A = name to IPv4 address
  ttl     = 300 # others may remember the answer for 5 minutes
  records = [aws_eip.api.public_ip]
}
