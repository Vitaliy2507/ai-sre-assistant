variable "aws_region" {
  description = "The AWS region to deploy resources in."
  type        = string
  default     = "us-east-1"
}
variable "environment" {
  description = "The environment to deploy resources in."
  type        = string
  default     = "dev"
}
variable "vpc_cidr" {
  description = "IPv4 CIDR block for the VPC."
  type        = string
  default     = "10.0.0.0/16"
}
variable "subnets" {
  description = "VPC subnet configuration."

  type = map(object({
    cidr      = string
    az_suffix = string
    public    = bool
  }))

  default = {
    public-a = {
      cidr      = "10.0.1.0/24"
      az_suffix = "a"
      public    = true
    }

    public-b = {
      cidr      = "10.0.2.0/24"
      az_suffix = "b"
      public    = true
    }

    private-a = {
      cidr      = "10.0.11.0/24"
      az_suffix = "a"
      public    = false
    }

    private-b = {
      cidr      = "10.0.12.0/24"
      az_suffix = "b"
      public    = false
    }
  }
}