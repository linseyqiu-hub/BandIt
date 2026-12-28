# --- Alarms -----------------------------------------------------------------
# WHAT: log line or number -> metric -> alarm -> mailing list -> email.
# WHY:  something can break while we sleep. The alarms live in base/, so they
#       also work for every new server.

# The mailing list. The email address is added once by hand, because this
# repo is public.
resource "aws_sns_topic" "alerts" {
  name = "bandit-alerts"
}

locals {
  # Alarms that search the API's log. "words" = what CloudWatch looks for.
  # A "?" before the words means OR.
  # A longer "seconds" does not make an alarm slower. It only keeps the alarm
  # on longer, so the same problem doesn't send a new email every few minutes.
  log_alarms = {
    redis-down = {
      words   = "?\"limiter unavailable\" ?\"redis=down\""
      times   = 1
      seconds = 900
      help    = "Redis does not answer. /score works, /feedback returns 503. Check: docker compose ps redis"
    }
    server-error = {
      words   = "\"status=500\""
      times   = 1
      seconds = 300
      help    = "A request failed with an unexpected error. Search the api log for ERROR."
    }
    claude-failing = {
      words   = "\"llm failed\""
      times   = 3
      seconds = 300
      help    = "Claude failed 3 times in 5 minutes. /score still works. Check the credits and status.claude.com"
    }
    api-restarted = {
      words   = "\"app ready\""
      times   = 1
      seconds = 300
      help    = "The API started. Normal after a deploy or rebuild. If not, it crashed: check the lines before the start."
    }
    daily-limit = {
      words   = "\"bucket=global_daily\""
      times   = 1
      seconds = 3600
      help    = "All feedbacks of today are used (FEEDBACK_GLOBAL_DAILY). Real users, or somebody abusing it?"
    }
  }

  # Alarms on the numbers from the CloudWatch agent (terraform/server/agent.json).
  number_alarms = {
    memory-high = {
      metric = "mem_used_percent"
      labels = {}
      limit  = 85
      help   = "Memory is almost full. Linux may soon kill a container. Check: docker stats"
    }
    system-disk-full = {
      metric = "disk_used_percent"
      labels = { path = "/", fstype = "xfs" }
      limit  = 80
      help   = "The system disk is almost full. Old images? Check: docker system df"
    }
    data-disk-full = {
      metric = "disk_used_percent"
      labels = { path = "/data", fstype = "xfs" }
      limit  = 80
      help   = "The data disk is almost full. Check: du -sh /data/*"
    }
  }
}

# Searches every new line of the API's log and counts the hits.
resource "aws_cloudwatch_log_metric_filter" "log" {
  for_each = local.log_alarms

  name           = each.key
  log_group_name = aws_cloudwatch_log_group.app["api"].name
  pattern        = each.value.words

  metric_transformation {
    namespace = "BandIt"
    name      = each.key
    value     = "1"
  }
}

resource "aws_cloudwatch_metric_alarm" "log" {
  for_each = local.log_alarms

  alarm_name          = "bandit-${each.key}"
  alarm_description   = each.value.help
  namespace           = "BandIt"
  metric_name         = aws_cloudwatch_log_metric_filter.log[each.key].name
  statistic           = "Sum"
  period              = each.value.seconds
  evaluation_periods  = 1
  comparison_operator = "GreaterThanOrEqualToThreshold"
  threshold           = each.value.times

  # No hits = no data. That is the good case.
  treat_missing_data = "notBreaching"

  actions_enabled = var.alarms_on
  alarm_actions   = [aws_sns_topic.alerts.arn]
}

resource "aws_cloudwatch_metric_alarm" "number" {
  for_each = local.number_alarms

  alarm_name          = "bandit-${each.key}"
  alarm_description   = each.value.help
  namespace           = "BandIt"
  metric_name         = each.value.metric
  dimensions          = each.value.labels
  statistic           = "Average"
  period              = 60
  evaluation_periods  = 5 # 5 minutes in a row, so one short peak is no alarm
  comparison_operator = "GreaterThanThreshold"
  threshold           = each.value.limit

  # No numbers = the server is off. The outside check tells us about that.
  treat_missing_data = "notBreaching"

  actions_enabled = var.alarms_on
  alarm_actions   = [aws_sns_topic.alerts.arn]
}
