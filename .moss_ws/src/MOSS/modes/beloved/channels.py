from MOSS.manifests.channels import *
from ghoshell_moss.core import new_command

from framework.primitives.gather import gather
from moss_in_reachy_mini.channel import reachy_mini_chan
from moss_in_reachy_mini.favorability import favorability_chan

main.build.add_command(new_command(gather))
main.import_channels(reachy_mini_chan)
main.import_channels(favorability_chan)
