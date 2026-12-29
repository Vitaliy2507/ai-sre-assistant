output "vpc_id" {
  description = "VPC ID."
  value       = aws_vpc.main.id
}

output "public_subnet_ids" {
  description = "Public subnet IDs."

  value = [
    for name, subnet in aws_subnet.main :
    subnet.id if var.subnets[name].public
  ]
}

output "private_subnet_ids" {
  description = "Private subnet IDs."

  value = [
    for name, subnet in aws_subnet.main :
    subnet.id if !var.subnets[name].public
  ]
}