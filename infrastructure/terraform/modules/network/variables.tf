variable "aws_region" {
  description = "AWS region."
  type        = string
}

variable "environment" {
  description = "Deployment environment."
  type        = string
}

variable "vpc_cidr" {
  description = "IPv4 CIDR block for the VPC."
  type        = string
}

variable "subnets" {
  description = "VPC subnet configuration."

  type = map(object({
    cidr      = string
    az_suffix = string
    public    = bool
  }))
}