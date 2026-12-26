# The private network, and its way to the internet.

# WHAT: our own private network inside AWS.
# WHY:  the server needs a network to live in. Nobody else is in this one.
resource "aws_vpc" "main" {
  cidr_block           = "10.0.0.0/16" # private addresses 10.0.0.0 - 10.0.255.255
  enable_dns_support   = true
  enable_dns_hostnames = true

  tags = { Name = "bandit" }
}

# WHAT: the door between our network and the internet.
# WHY:  it also swaps the public IP and the private IP in both directions.
resource "aws_internet_gateway" "main" {
  vpc_id = aws_vpc.main.id

  tags = { Name = "bandit" }
}

# WHAT: a smaller part of the network, in one zone.
# WHY:  the zone must be the same as the data disk, so we read it from base/.
resource "aws_subnet" "public" {
  vpc_id                  = aws_vpc.main.id
  cidr_block              = "10.0.1.0/24" # 10.0.1.0 - 10.0.1.255
  availability_zone       = data.terraform_remote_state.base.outputs.availability_zone
  map_public_ip_on_launch = false # no temporary public IP, only our Elastic IP

  tags = { Name = "bandit-public" }
}

# WHAT: a list of directions for traffic that leaves the subnet.
resource "aws_route_table" "public" {
  vpc_id = aws_vpc.main.id

  tags = { Name = "bandit-public" }
}

# "Everything that is not inside our network goes to the internet gateway."
resource "aws_route" "internet" {
  route_table_id         = aws_route_table.public.id
  destination_cidr_block = "0.0.0.0/0"
  gateway_id             = aws_internet_gateway.main.id
}

# Tells the subnet to use this list of directions.
resource "aws_route_table_association" "public" {
  subnet_id      = aws_subnet.public.id
  route_table_id = aws_route_table.public.id
}
