# The server, and the order in which things happen (decisions 7 and 8).

# AWS keeps the ID of the newest Amazon Linux 2023 image under this name.
data "aws_ssm_parameter" "al2023" {
  name = "/aws/service/ami-amazon-linux-latest/al2023-ami-kernel-default-x86_64"
}

# WHAT: a virtual network card. It holds the private IP and the security group.
# WHY:  it can exist before the server, so the public IP can be ready first.
resource "aws_network_interface" "server" {
  subnet_id       = aws_subnet.public.id
  private_ips     = [var.private_ip]
  security_groups = [aws_security_group.server.id]

  tags = { Name = "bandit-server" }
}

# Saves this in AWS's network: "traffic for our Elastic IP goes to this card".
resource "aws_eip_association" "server" {
  allocation_id        = data.terraform_remote_state.base.outputs.eip_allocation_id
  network_interface_id = aws_network_interface.server.id

  # AWS only accepts a public IP in a network that has an internet gateway.
  depends_on = [aws_internet_gateway.main]
}

# WHAT: the virtual machine.
resource "aws_instance" "server" {
  ami                  = data.aws_ssm_parameter.al2023.insecure_value
  instance_type        = var.instance_type
  iam_instance_profile = aws_iam_instance_profile.server.name

  # The scripts from boot.tf. They run only on a server's first start, so a
  # change in them means: replace the server. `terraform plan` shows it first.
  user_data_base64            = local.user_data
  user_data_replace_on_change = true

  # Start with the card that already has the public IP.
  primary_network_interface {
    network_interface_id = aws_network_interface.server.id
  }

  # The address where the server gets its AWS login.
  metadata_options {
    http_endpoint               = "enabled"
    http_tokens                 = "required" # only the safer version 2
    http_put_response_hop_limit = 1          # containers can't reach it
  }

  # The system disk. It is deleted with the server.
  root_block_device {
    volume_size           = var.system_disk_gb
    volume_type           = "gp3"
    encrypted             = true
    delete_on_termination = true
  }

  tags = { Name = "bandit-server" }

  # Don't replace a running server when a newer Linux image comes out.
  # A new server still starts with the newest one.
  lifecycle {
    ignore_changes = [ami]
  }

  # These are not mentioned above, so Terraform would create them at the same
  # time as the server. The server needs them from its first second.
  depends_on = [
    aws_eip_association.server,
    aws_route.internet,
    aws_route_table_association.public,
    aws_vpc_security_group_egress_rule.https,
    aws_iam_role_policy_attachment.ssm,
    aws_iam_role_policy.app,
  ]
}

# Tells AWS: "this server may read and write our data disk".
# This is only possible after the server exists.
resource "aws_volume_attachment" "data" {
  device_name = "/dev/sdf"
  volume_id   = data.terraform_remote_state.base.outputs.data_volume_id
  instance_id = aws_instance.server.id

  # On destroy: turn the server off first, so all data is written to the disk.
  stop_instance_before_detaching = true
}
