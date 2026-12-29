resource "aws_eip" "nat" {
  domain = "vpc"

  tags = {
    Name = "ai-sre-assistant-${var.environment}-nat-eip"
  }
}

resource "aws_nat_gateway" "main" {
  allocation_id = aws_eip.nat.id
  subnet_id     = aws_subnet.main["public-a"].id

  depends_on = [aws_internet_gateway.main]

  tags = {
    Name = "ai-sre-assistant-${var.environment}-nat"
  }
}

resource "aws_route_table" "private" {
  vpc_id = aws_vpc.main.id

  tags = {
    Name = "ai-sre-assistant-${var.environment}-private-rt"
  }
}

resource "aws_route" "private_internet" {
  route_table_id         = aws_route_table.private.id
  destination_cidr_block = "0.0.0.0/0"
  nat_gateway_id         = aws_nat_gateway.main.id
}

resource "aws_route_table_association" "private" {
  for_each = {
    for name, subnet in var.subnets :
    name => subnet if !subnet.public
  }

  subnet_id      = aws_subnet.main[each.key].id
  route_table_id = aws_route_table.private.id
}
