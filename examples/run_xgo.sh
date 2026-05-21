#!/bin/bash

sshpass -p 'yahboom' ssh -o StrictHostKeyChecking=no pi@192.168.1.86 << 'EOF'
cd Dev/moss-in-xgo
source .venv/bin/activate
python src/moss_in_xgo/moss_in_xgo.py
EOF
