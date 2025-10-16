# generate.py

import torch
import torchvision.utils as vutils
import os

# Importar nossas próprias classes e configurações
import config as cfg
from models import Generator

# Parâmetros
MODEL_PATH = 'saved_models/generator_celeba.pth'
OUTPUT_DIR = 'generated_faces'
NUM_IMAGES = 64 # Quantas imagens você quer gerar

# Criar a pasta de saída se não existir
os.makedirs(OUTPUT_DIR, exist_ok=True)

# Decidir qual dispositivo usar
device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# --- 1. CARREGAR O GERADOR TREINADO ---

# Instanciar o modelo com a mesma arquitetura do treinamento
netG = Generator(cfg.NZ, cfg.NGF, cfg.NC).to(device)

# Carregar o "cérebro" do artista (os pesos treinados)
netG.load_state_dict(torch.load(MODEL_PATH))

# Colocar o modelo em modo de avaliação. Isso é importante!
# Desativa coisas como o Dropout, que só são usadas no treinamento.
netG.eval()

print("Modelo do Gerador carregado com sucesso.")

# --- 2. GERAR E SALVAR AS IMAGENS ---

# Não precisamos calcular gradientes para a geração, economiza memória
with torch.no_grad():
    # Criar um lote de "inspiração" (ruído)
    noise = torch.randn(NUM_IMAGES, cfg.NZ, 1, 1, device=device)
    
    # Pedir ao artista para pintar
    fake_images = netG(noise).detach().cpu()

# Salvar a grade de imagens geradas
vutils.save_image(fake_images, f"{OUTPUT_DIR}/novos_rostos2.png", normalize=True)

print(f"{NUM_IMAGES} novos rostos foram gerados e salvos em {OUTPUT_DIR}/novos_rostos.png")