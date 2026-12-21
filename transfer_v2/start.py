from optim import *
import safetensors.torch
rank=int(os.environ['LOCAL_RANK'])
torch.cuda.set_device(rank)
dist.init_process_group('nccl',device_id=torch.device('cuda',rank))
sys.path.append(str(P/'Lance'))
from modeling.vit.qwen2_5_vl_vit import Qwen2_5_VisionTransformerPretrainedModel
say('ready for input')
while not (TMP/'under.ready').exists():time.sleep(2)
from run import main
main(rank)
dist.destroy_process_group()
