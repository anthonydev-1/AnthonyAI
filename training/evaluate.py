"""Basic checkpoint smoke test and sample generation."""
import argparse, torch
from ai_engine.model import AnthonyTransformer, ModelConfig
from ai_engine.generate import generate

def main():
    p=argparse.ArgumentParser(); p.add_argument("--checkpoint",default="checkpoints/anthony_ai.pt"); p.add_argument("--prompt",default="User: Hello.\nAssistant:"); a=p.parse_args()
    device="cuda" if torch.cuda.is_available() else "cpu"
    ckpt=torch.load(a.checkpoint,map_location=device,weights_only=False)
    cfg=ModelConfig(**ckpt["model_config"]); model=AnthonyTransformer(cfg).to(device)
    model.load_state_dict(ckpt["model"])
    print(generate(model,a.prompt,device=device))
if __name__=="__main__": main()
