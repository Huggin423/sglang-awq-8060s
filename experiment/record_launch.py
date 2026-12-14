"""Record actual running Docker configuration while omitting the ephemeral admin credential."""
import json
from pathlib import Path
import shlex
import subprocess
root=Path(__file__).resolve().parent
name_file=root/'raw/container-name.txt'
name=name_file.read_text().strip() if name_file.exists() else 'sysopt-v2-native'
obj=json.loads(subprocess.check_output(['docker','inspect',name]))[0]
args=['docker','run','-d','--name',obj['Name'].lstrip('/'),'--network',obj['HostConfig']['NetworkMode']]
for d in obj['HostConfig']['Devices']: args+=['--device',d['PathOnHost']+':'+d['PathInContainer']+':'+d['CgroupPermissions']]
for cap in obj['HostConfig']['CapAdd']: args+=['--cap-add',cap]
for grp in obj['HostConfig']['GroupAdd']: args+=['--group-add',grp]
args+=['--shm-size',str(obj['HostConfig']['ShmSize'])]
for entry in obj['Config']['Env']:
    if entry.split('=',1)[0] in {'HF_HUB_OFFLINE','SGLANG_USE_AITER','SGLANG_MAMBA_CONV_DTYPE','SGLANG_LOG_FORWARD_ITERS','XDG_CACHE_HOME','TRITON_CACHE_DIR'}:
        args+=['-e',entry]
for bind in obj['HostConfig']['Binds']: args+=['-v',bind]
args+=[obj['Image'],*obj['Config']['Cmd']]
key_i=args.index('--admin-api-key')+1
args[key_i]='ADMIN_KEY_PLACEHOLDER'
command=shlex.join(args).replace('ADMIN_KEY_PLACEHOLDER','"$(cat .admin)"')
(root/'raw/launch_command.sh').write_text('#!/usr/bin/env bash\n# Reconstructed from the live container. Run from the experiment directory.\n'+command+'\n')
