# Which connections are allowed. Anything without a rule is dropped.
# Replies to allowed connections are always allowed (security groups are stateful).

resource "aws_security_group" "server" {
  name        = "bandit-server"
  description = "BandIt server: in 80 and 443, out 443"
  vpc_id      = aws_vpc.main.id

  tags = { Name = "bandit-server" }
}

# IN: HTTPS, for users. Caddy will listen here.
resource "aws_vpc_security_group_ingress_rule" "https" {
  security_group_id = aws_security_group.server.id
  description       = "HTTPS from anyone"
  cidr_ipv4         = "0.0.0.0/0"
  from_port         = 443
  to_port           = 443
  ip_protocol       = "tcp"
}

# IN: HTTP. Caddy sends visitors to HTTPS, and Let's Encrypt can use it.
resource "aws_vpc_security_group_ingress_rule" "http" {
  security_group_id = aws_security_group.server.id
  description       = "HTTP from anyone, redirected to HTTPS"
  cidr_ipv4         = "0.0.0.0/0"
  from_port         = 80
  to_port           = 80
  ip_protocol       = "tcp"
}

# There is no port 22 on purpose: we log in with SSM, not SSH.

# OUT: only HTTPS. Terraform removes AWS's default "allow everything out" rule,
# so without this rule the server could not reach anything, not even SSM.
resource "aws_vpc_security_group_egress_rule" "https" {
  security_group_id = aws_security_group.server.id
  description       = "HTTPS to anywhere"
  cidr_ipv4         = "0.0.0.0/0"
  from_port         = 443
  to_port           = 443
  ip_protocol       = "tcp"
}
