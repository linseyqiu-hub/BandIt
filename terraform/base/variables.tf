# Values we may want to change, in one place.

variable "region" {
  description = "AWS region. The account is limited to Ohio."
  type        = string
  default     = "us-east-2"
}

variable "availability_zone" {
  description = "Zone of the data disk. The server must be in the same zone."
  type        = string
  default     = "us-east-2a"
}

variable "data_disk_gb" {
  description = "Size of the data disk in GB."
  type        = number
  default     = 10
}

variable "images_to_keep" {
  description = "How many images each ECR repository keeps. Older ones are deleted."
  type        = number
  default     = 10
}

variable "domain" {
  description = "Our domain. Its Route 53 zone was made once by hand."
  type        = string
  default     = "essay-buddy.me"
}

variable "alarms_on" {
  description = "true = alarms send email. false = they only show in AWS (while building)."
  type        = bool
  default     = false
}
