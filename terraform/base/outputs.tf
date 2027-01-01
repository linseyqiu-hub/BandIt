# Values that server/ reads from this folder's state file.

output "eip_allocation_id" {
  description = "ID of the Elastic IP, used to link it to the network card."
  value       = aws_eip.api.allocation_id
}

output "eip_public_ip" {
  description = "The public IP address itself."
  value       = aws_eip.api.public_ip
}

output "data_volume_id" {
  description = "ID of the data disk, used to link it to the server."
  value       = aws_ebs_volume.data.id
}

output "availability_zone" {
  description = "Zone of the data disk. The server must use the same one."
  value       = aws_ebs_volume.data.availability_zone
}

output "ecr_repository_urls" {
  description = "Full address of each ECR repository, used to push and pull images."
  value       = { for name, repo in aws_ecr_repository.app : name => repo.repository_url }
}

output "ecr_repository_arns" {
  description = "AWS's full names of the repositories, used in the server's permissions."
  value       = [for repo in aws_ecr_repository.app : repo.arn]
}

output "csv_bucket" {
  description = "Name of the bucket with the essay CSV."
  value       = aws_s3_bucket.csv.bucket
}

output "csv_bucket_arn" {
  description = "AWS's full name of the CSV bucket, used in the server's permissions."
  value       = aws_s3_bucket.csv.arn
}

output "api_domain" {
  description = "Public name of the API. Caddy gets the certificate for it."
  value       = aws_route53_record.api.fqdn
}

output "log_group_arns" {
  description = "AWS's full names of the log groups, used in the server's permissions."
  value       = [for group in aws_cloudwatch_log_group.app : group.arn]
}

output "alerts_topic_arn" {
  description = "AWS's full name of the mailing list. Needed once, to add an email address."
  value       = aws_sns_topic.alerts.arn
}

output "site_bucket" {
  description = "Name of the website's bucket. frontend/upload.sh uses it."
  value       = aws_s3_bucket.site.bucket
}

output "site_cloudfront_name" {
  description = "CloudFront's own name for the website. Useful for tests."
  value       = aws_cloudfront_distribution.site.domain_name
}
