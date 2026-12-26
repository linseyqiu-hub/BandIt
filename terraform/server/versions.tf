# Which tools this folder needs, and where its state is saved.

terraform {
  required_version = ">= 1.15.0"

  required_providers {
    aws = {
      source  = "hashicorp/aws"
      version = "6.75.0"
    }
  }

  # Same bucket as base/, but a different file. So `terraform destroy` here
  # can never delete anything that belongs to base/.
  backend "s3" {
    bucket       = "bandit-tfstate-f3c2f664"
    key          = "server/terraform.tfstate"
    region       = "us-east-2"
    encrypt      = true
    use_lockfile = true
  }
}

provider "aws" {
  region = var.region

  default_tags {
    tags = {
      project    = "bandit"
      env        = "prod"
      managed_by = "terraform"
      stack      = "server"
    }
  }
}

# Reads the outputs of base/ (IP, disk, zone) from its state file in S3.
# This only reads. It never changes base/.
data "terraform_remote_state" "base" {
  backend = "s3"

  config = {
    bucket = "bandit-tfstate-f3c2f664"
    key    = "base/terraform.tfstate"
    region = "us-east-2"
  }
}
