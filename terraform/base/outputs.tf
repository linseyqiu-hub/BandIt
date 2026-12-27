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
