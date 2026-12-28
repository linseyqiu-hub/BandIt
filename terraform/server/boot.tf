# What a new server gets on its first start: 7 files, then "run boot.sh".
# AWS passes this text to the server, and cloud-init (part of Amazon Linux)
# reads it once.

locals {
  # Git on Windows can add an invisible character at every line end. Linux
  # scripts break on it, so we remove it here.
  scripts = {
    for name in ["boot.sh", "deploy.sh", "compose.prod.yaml", "Caddyfile", "agent.json"] :
    name => replace(file("${path.module}/${name}"), "\r\n", "\n")
  }
  config_env = replace(file("${path.module}/../../env/config.env"), "\r\n", "\n")

  base = data.terraform_remote_state.base.outputs

  # The part before "/" in the ECR address.
  registry = split("/", local.base.ecr_repository_urls["bandit-api"])[0]

  # Let's Encrypt has a test service with much higher limits. Browsers don't
  # trust its certificates, so it is only for building.
  acme_ca = (var.real_certificate
    ? "https://acme-v02.api.letsencrypt.org/directory"
  : "https://acme-staging-v02.api.letsencrypt.org/directory")

  # Values that the scripts and Caddy need. No secrets.
  server_env = <<-EOT
    AWS_REGION=${var.region}
    REGISTRY=${local.registry}
    VOLUME_ID=${local.base.data_volume_id}
    API_DOMAIN=${local.base.api_domain}
    ACME_CA=${local.acme_ca}
  EOT

  boot_config = {
    write_files = [
      { path = "/opt/bandit/server.env", permissions = "0644", content = local.server_env },
      { path = "/opt/bandit/config.env", permissions = "0644", content = local.config_env },
      { path = "/opt/bandit/compose.prod.yaml", permissions = "0644", content = local.scripts["compose.prod.yaml"] },
      { path = "/opt/bandit/Caddyfile", permissions = "0644", content = local.scripts["Caddyfile"] },
      { path = "/opt/bandit/agent.json", permissions = "0644", content = local.scripts["agent.json"] },
      { path = "/opt/bandit/deploy.sh", permissions = "0755", content = local.scripts["deploy.sh"] },
      { path = "/opt/bandit/boot.sh", permissions = "0755", content = local.scripts["boot.sh"] },
    ]
    runcmd = ["/opt/bandit/boot.sh"]
  }

  # AWS allows only 16 KB, so the text is compressed. cloud-init unpacks it.
  user_data = base64gzip("#cloud-config\n${jsonencode(local.boot_config)}\n")
}
