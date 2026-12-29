resource "aws_vpc" "main" {
  cidr_block           = var.vpc_cidr
  enable_dns_support   = true
  enable_dns_hostnames = true
  tags = {
    Name = "ai-sre-assistant-${var.environment}-vpc"
  }
}

resource "aws_subnet" "main" {
  for_each = var.subnets

  vpc_id                  = aws_vpc.main.id
  cidr_block              = each.value.cidr
  availability_zone       = "${var.aws_region}${each.value.az_suffix}"
  map_public_ip_on_launch = each.value.public

  tags = {
    Name = "ai-sre-assistant-${var.environment}-${each.key}"
  }
}