# --- Log groups -------------------------------------------------------------
# WHAT: six folders for logs in CloudWatch: one for each container, and one
#       for the boot script.
# WHY:  they live in base/, so the logs are still there after the server is
#       destroyed. The alarms will watch these folders too.
resource "aws_cloudwatch_log_group" "app" {
  for_each = toset(["api", "caddy", "chroma", "redis", "ingest", "boot"])

  name              = "/bandit/prod/${each.key}"
  retention_in_days = 30 # AWS deletes older lines by itself
}
