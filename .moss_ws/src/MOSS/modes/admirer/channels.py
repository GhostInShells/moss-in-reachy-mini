from MOSS.manifests.channels import *
from ghoshell_moss.core import new_command

from framework.primitives.gather import gather

main.build.add_command(new_command(gather))
