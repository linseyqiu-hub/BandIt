variable "region" {
  description = "AWS region. The account is limited to Ohio."
  type        = string
  default     = "us-east-2"
}

variable "instance_type" {
  description = "Server type: 2 CPUs and 8 GB memory. Allowed on the Free plan."
  type        = string
  default     = "m7i-flex.large"
}

variable "system_disk_gb" {
  description = "Size of the system disk in GB (Linux, Docker, images)."
  type        = number
  default     = 30
}

variable "private_ip" {
  description = "Fixed private IP of the server inside our network."
  type        = string
  default     = "10.0.1.20"
}

variable "real_certificate" {
  description = "false = test certificate while building. true = real one for the launch."
  type        = bool
  default     = false
}
