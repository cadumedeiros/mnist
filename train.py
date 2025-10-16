# train.py

import torch
import torch.nn as nn
import torch.optim as optim
import torchvision.utils as vutils
import os
import time

# Importar nossas próprias classes e configurações
import config as cfg
from models import Generator, Discriminator
from data_loader import get_dataloader


if __name__ == '__main__':
    # Decidir qual dispositivo usar (GPU se disponível)
    device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")
    print(f"Usando o dispositivo: {device}")

    # --- 1. PREPARAÇÃO ---

    # Criar a pasta de resultados se não existir
    os.makedirs(cfg.RESULTS_PATH, exist_ok=True)

    # Obter o DataLoader
    dataloader = get_dataloader(cfg.IMAGE_SIZE, cfg.BATCH_SIZE, cfg.NUM_WORKERS)

    # Criar as redes
    netG = Generator(cfg.NZ, cfg.NGF, cfg.NC).to(device)
    netD = Discriminator(cfg.NC, cfg.NDF).to(device)

    # Inicializar pesos (prática recomendada para DCGANs)
    def weights_init(m):
        classname = m.__class__.__name__
        if classname.find('Conv') != -1:
            nn.init.normal_(m.weight.data, 0.0, 0.02)
        elif classname.find('BatchNorm') != -1:
            nn.init.normal_(m.weight.data, 1.0, 0.02)
            nn.init.constant_(m.bias.data, 0)
    netG.apply(weights_init)
    netD.apply(weights_init)

    # Definir função de perda e otimizadores
    criterion = nn.BCELoss()
    optimizerD = optim.Adam(netD.parameters(), lr=cfg.LR, betas=(cfg.BETA1, 0.999))
    optimizerG = optim.Adam(netG.parameters(), lr=cfg.LR, betas=(cfg.BETA1, 0.999))

    # Criar um lote de ruído fixo para visualizar o progresso do Gerador
    fixed_noise = torch.randn(64, cfg.NZ, 1, 1, device=device)

    # Rótulos para o treinamento
    real_label = 1.
    fake_label = 0.

    print("Iniciando o treinamento...")

    start_time = time.time()

    # --- 2. O LOOP DE TREINAMENTO ---

    for epoch in range(cfg.NUM_EPOCHS):
        for i, data in enumerate(dataloader, 0):
            
            ############################
            # (1) Atualizar a rede Discriminadora: maximizar log(D(x)) + log(1 - D(G(z)))
            ###########################
            
            # --- Treinar com o lote de imagens REAIS ---
            netD.zero_grad()
            real_cpu = data[0].to(device)
            b_size = real_cpu.size(0)
            label = torch.full((b_size,), real_label, dtype=torch.float, device=device)
            
            output = netD(real_cpu).view(-1)
            errD_real = criterion(output, label)
            errD_real.backward()
            D_x = output.mean().item()

            # --- Treinar com o lote de imagens FALSAS ---
            noise = torch.randn(b_size, cfg.NZ, 1, 1, device=device)
            fake = netG(noise)
            label.fill_(fake_label)
            
            output = netD(fake.detach()).view(-1)
            errD_fake = criterion(output, label)
            errD_fake.backward()
            D_G_z1 = output.mean().item()
            
            # Somar os erros e dar um passo de otimização
            errD = errD_real + errD_fake
            optimizerD.step()

            ############################
            # (2) Atualizar a rede Geradora: maximizar log(D(G(z)))
            ###########################
            netG.zero_grad()
            label.fill_(real_label) # O Gerador quer que o Discriminador pense que as imagens falsas são REAIS
            
            output = netD(fake).view(-1)
            errG = criterion(output, label)
            errG.backward()
            D_G_z2 = output.mean().item()
            optimizerG.step()
            
            # --- Relatório de Progresso ---
            if i % 50 == 0:
                print(f'[{epoch+1}/{cfg.NUM_EPOCHS}][{i}/{len(dataloader)}] '
                    f'Loss_D: {errD.item():.4f} Loss_G: {errG.item():.4f} '
                    f'D(x): {D_x:.4f} D(G(z)): {D_G_z1:.4f} / {D_G_z2:.4f}')

        # --- Salvar Imagens Geradas no final de cada época ---
        if (epoch + 1) % 5 == 0:
            with torch.no_grad():
                fake_samples = netG(fixed_noise).detach().cpu()
            vutils.save_image(fake_samples, f"{cfg.RESULTS_PATH}/fake_samples_epoch_{epoch+1}.png", normalize=True)
            print(f"*** Imagem de amostra da época {epoch+1} salva! ***")
        
        # SALVA O CHECKPOINT DO MODELO
        if (epoch + 1) % 5 == 0:
            os.makedirs('saved_models', exist_ok=True)
            torch.save(netG.state_dict(), f'saved_models/generator_epoch_{epoch+1}.pth')
            print(f"*** Checkpoint do Gerador da época {epoch+1} salvo! ***")

    end_time = time.time()
    print("Treinamento finalizado.")

    # --- Calcular e exibir o tempo total ---
    total_seconds = end_time - start_time
    hours, rem = divmod(total_seconds, 3600)
    minutes, seconds = divmod(rem, 60)
    print(f"Tempo total de treinamento: {int(hours):02d}h {int(minutes):02d}m {int(seconds):02d}s")

    # --- SALVAR O MODELO TREINADO ---
    # Criar a pasta para os modelos se não existir
    os.makedirs('saved_models', exist_ok=True)
    torch.save(netG.state_dict(), 'saved_models/generator_celeba.pth')
    print("Modelo do Gerador salvo em saved_models/generator_celeba.pth")