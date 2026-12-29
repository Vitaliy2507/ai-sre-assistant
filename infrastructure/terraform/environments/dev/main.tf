module "network" {
  source = "../../modules/network"

  aws_region  = var.aws_region
  environment = var.environment
  vpc_cidr    = var.vpc_cidr
  subnets     = var.subnets
}