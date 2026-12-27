# --- ECR repositories -------------------------------------------------------
# WHAT: two folders inside ECR. Each one keeps all versions of ONE image.
# WHY:  the server downloads our images from here. They live in base/, so the
#       images survive when the server is destroyed.

# for_each = "make one copy of this block for each name in the list".
# each.key = the name of the current copy.
resource "aws_ecr_repository" "app" {
  for_each = toset(["bandit-api", "bandit-ingest"])

  name = each.key

  # A pushed tag can never be overwritten, so bandit-api:3df35aa always means
  # the code of commit 3df35aa.
  image_tag_mutability = "IMMUTABLE"
}

# Cleanup: keep the newest images, delete the older ones.
resource "aws_ecr_lifecycle_policy" "keep_newest" {
  for_each = aws_ecr_repository.app

  repository = each.value.name

  policy = jsonencode({
    rules = [
      {
        rulePriority = 1
        description  = "Keep only the newest ${var.images_to_keep} images"
        selection = {
          tagStatus   = "any"
          countType   = "imageCountMoreThan"
          countNumber = var.images_to_keep
        }
        action = {
          type = "expire"
        }
      }
    ]
  })
}
