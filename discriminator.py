import torch
import torch.nn as nn

# --- Definindo a arquitetura do Discriminador ---

class Discriminator(nn.Module):
    def __init__(self, nc, ndf):
        """
        Inicializador da classe do Discriminador.
        Parâmetros:
            nc:  Número de canais na imagem de entrada (1 para MNIST).
            ndf: Tamanho das feature maps do discriminador (profundidade).
        """
        super(Discriminator, self).__init__()
        self.main = nn.Sequential(
            # Entrada: (nc) x 64 x 64
            # Camada 1: Convolução
            # (nc x 64 x 64) -> (ndf x 32 x 32)
            nn.Conv2d(in_channels=nc, out_channels=ndf, kernel_size=4, stride=2, padding=1, bias=False),
            nn.LeakyReLU(0.2, inplace=True),

            # Camada 2:
            # (ndf x 32 x 32) -> (ndf*2 x 16 x 16)
            nn.Conv2d(ndf, ndf * 2, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 2),
            nn.LeakyReLU(0.2, inplace=True),

            # Camada 3:
            # (ndf*2 x 16 x 16) -> (ndf*4 x 8 x 8)
            nn.Conv2d(ndf * 2, ndf * 4, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 4),
            nn.LeakyReLU(0.2, inplace=True),

            # Camada 4:
            # (ndf*4 x 8 x 8) -> (ndf*8 x 4 x 4)
            nn.Conv2d(ndf * 4, ndf * 8, 4, 2, 1, bias=False),
            nn.BatchNorm2d(ndf * 8),
            nn.LeakyReLU(0.2, inplace=True),

            # Camada 5: Final - A decisão
            # (ndf*8 x 4 x 4) -> (1 x 1 x 1)
            nn.Conv2d(ndf * 8, 1, 4, 1, 0, bias=False),
            # A função Sigmoid no final espreme o valor de saída
            # para o intervalo [0, 1], representando a probabilidade.
            nn.Sigmoid()
        )

    def forward(self, input):
        """
        Define a passagem para frente (forward pass) da rede.
        """
        return self.main(input)

# --- Vamos testar nossa arquitetura ---

# Parâmetros para o nosso modelo
nc = 1      # Número de canais de cor (escala de cinza)
ndf = 64    # Profundidade das feature maps (mesma base do gerador)

# Criar uma instância do Discriminador
netD = Discriminator(nc, ndf)

# Imprimir a arquitetura do modelo para verificação
print("--- Arquitetura do Discriminador ---")
print(netD)

# Teste: Vamos criar uma imagem falsa e passar pela rede
# para ver se o formato da saída está correto.
batch_size_teste = 4
# Imagem fake com (batch, canais, altura, largura)
fake_image = torch.randn(batch_size_teste, nc, 64, 64)

# Passa a imagem fake pelo discriminador
prediction = netD(fake_image)

print("\n--- Teste de Saída ---")
print(f"Formato da imagem de entrada: {fake_image.shape}")
print(f"Formato da previsão na saída: {prediction.shape}")
# Usamos .view(-1) para achatar a saída de (4, 1, 1, 1) para (4)
print(f"Valores de previsão (exemplo): {prediction.view(-1)}")
print("\nSucesso! O Discriminador está produzindo uma probabilidade para cada imagem do lote.")