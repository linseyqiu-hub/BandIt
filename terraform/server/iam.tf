# What the SERVER is allowed to do in our AWS account.

# WHAT: a role = an identity with permissions, but no password and no key.
# This part says who may use it: only EC2 servers.
resource "aws_iam_role" "server" {
  name = "bandit-server"

  assume_role_policy = jsonencode({
    Version = "2012-10-17"
    Statement = [{
      Effect    = "Allow"
      Action    = "sts:AssumeRole"
      Principal = { Service = "ec2.amazonaws.com" }
    }]
  })
}

# Permission: talk to SSM, so we can open a terminal without SSH.
# Chunk 3 adds secrets and images. Nothing else is allowed (least privilege).
resource "aws_iam_role_policy_attachment" "ssm" {
  role       = aws_iam_role.server.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

# WHAT: the wrapper that lets a server use the role. EC2 requires it.
resource "aws_iam_instance_profile" "server" {
  name = "bandit-server"
  role = aws_iam_role.server.name
}
