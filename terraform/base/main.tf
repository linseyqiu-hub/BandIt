# base/ = things that must survive when the server is destroyed.

# --- Elastic IP -------------------------------------------------------------
# WHAT: a public IP address that AWS reserves for us.
# WHY:  the address stays the same after every rebuild, so the DNS record for
#       the API never has to change.
resource "aws_eip" "api" {
  domain = "vpc"

  tags = {
    Name = "bandit-api"
  }
}

# --- Data disk --------------------------------------------------------------
# WHAT: a separate 10 GB disk on AWS's storage computers.
# WHY:  it keeps the certificates, Redis, Chroma and model files. The server's
#       own system disk is deleted with the server. This one is not.
resource "aws_ebs_volume" "data" {
  availability_zone = var.availability_zone
  size              = var.data_disk_gb
  type              = "gp3" # AWS's standard SSD type
  encrypted         = true

  tags = {
    Name = "bandit-data"
  }

  # Safety: Terraform refuses to delete this disk.
  # Remove this block on purpose when the project ends.
  lifecycle {
    prevent_destroy = true
  }
}
