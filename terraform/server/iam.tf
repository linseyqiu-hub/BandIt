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
# This AWS policy also allows reading any value in Parameter Store by its name.
# Only BandIt's values are in this account.
resource "aws_iam_role_policy_attachment" "ssm" {
  role       = aws_iam_role.server.name
  policy_arn = "arn:aws:iam::aws:policy/AmazonSSMManagedInstanceCore"
}

# WHAT: the wrapper that lets a server use the role. EC2 requires it.
resource "aws_iam_instance_profile" "server" {
  name = "bandit-server"
  role = aws_iam_role.server.name
}

# Permission: only what boot.sh and deploy.sh need.
resource "aws_iam_role_policy" "app" {
  name = "bandit-app"
  role = aws_iam_role.server.id

  policy = jsonencode({
    Version = "2012-10-17"
    Statement = [
      {
        Sid      = "ReadSettingsAndSecrets"
        Effect   = "Allow"
        Action   = "ssm:GetParameter"
        Resource = "arn:aws:ssm:${var.region}:${data.aws_caller_identity.current.account_id}:parameter/bandit/prod/*"
      },
      {
        # AWS allows no smaller scope for the login itself.
        Sid      = "LogInToECR"
        Effect   = "Allow"
        Action   = "ecr:GetAuthorizationToken"
        Resource = "*"
      },
      {
        # Download only. The server can't upload or delete images.
        Sid    = "DownloadImages"
        Effect = "Allow"
        Action = [
          "ecr:BatchCheckLayerAvailability",
          "ecr:GetDownloadUrlForLayer",
          "ecr:BatchGetImage",
        ]
        Resource = local.base.ecr_repository_arns
      },
      {
        Sid      = "ReadCSV"
        Effect   = "Allow"
        Action   = "s3:GetObject"
        Resource = "${local.base.csv_bucket_arn}/*"
      },
      {
        # Write only. The server can't read or delete logs.
        Sid      = "WriteLogs"
        Effect   = "Allow"
        Action   = ["logs:CreateLogStream", "logs:PutLogEvents"]
        Resource = [for arn in local.base.log_group_arns : "${arn}:*"]
      },
      {
        # AWS allows no smaller resource here, so we limit it by the name space.
        Sid       = "SendMemoryAndDiskNumbers"
        Effect    = "Allow"
        Action    = "cloudwatch:PutMetricData"
        Resource  = "*"
        Condition = { StringEquals = { "cloudwatch:namespace" = "BandIt" } }
      },
    ]
  })
}

# Gives us the account number, so it isn't written in this public repo.
data "aws_caller_identity" "current" {}
