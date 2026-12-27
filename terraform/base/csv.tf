# --- CSV bucket -------------------------------------------------------------
# WHAT: a private S3 bucket for ielts_relabeled_v3.csv.
# WHY:  the CSV is not in the public repo, and the server needs it once, for
#       ingest. We upload the file by hand.
resource "aws_s3_bucket" "csv" {
  # Bucket names are unique in all of AWS, so AWS adds random numbers.
  bucket_prefix = "bandit-csv-"
}

# Nobody on the internet can read it, even if someone makes a mistake later.
resource "aws_s3_bucket_public_access_block" "csv" {
  bucket = aws_s3_bucket.csv.id

  block_public_acls       = true
  block_public_policy     = true
  ignore_public_acls      = true
  restrict_public_buckets = true
}
