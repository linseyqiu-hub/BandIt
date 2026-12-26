output "instance_id" {
  description = "ID of the server."
  value       = aws_instance.server.id
}

output "public_ip" {
  description = "The Elastic IP from base/."
  value       = data.terraform_remote_state.base.outputs.eip_public_ip
}

output "login_command" {
  description = "Opens a terminal on the server."
  value       = "aws ssm start-session --target ${aws_instance.server.id}"
}
