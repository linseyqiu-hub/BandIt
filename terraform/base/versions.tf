# Which tools this folder needs, and where its state is saved.

terraform {
  # 1.15 or newer: older versions can't use `aws login` for the S3 state below.
  required_version = ">= 1.15.0"

  required_providers {
    # The AWS plugin: it translates these files into AWS API calls.
    aws = {
      source  = "hashicorp/aws"
      version = "6.75.0" # exact version, so every run behaves the same
    }
  }

  # State = Terraform's list of what it created. It is saved in our S3 bucket.
  # This block can't use variables, so the values are written directly.
  backend "s3" {
    bucket       = "bandit-tfstate-f3c2f664"
    key          = "base/terraform.tfstate" # server/ will use its own file
    region       = "us-east-2"
    encrypt      = true
    use_lockfile = true # stops two runs from changing the state at the same time
  }
}

provider "aws" {
  region = var.region

  # These tags are added to everything this folder creates.
  default_tags {
    tags = {
      project    = "bandit"
      env        = "prod"
      managed_by = "terraform"
      stack      = "base"
    }
  }
}
