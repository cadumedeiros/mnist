# data_loader.py

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

def get_dataloader(image_size, batch_size, num_workers):
    """Retorna um DataLoader para o dataset MNIST."""
    
    transform = transforms.Compose([
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5,), (0.5,)),
    ])

    # Baixar e carregar o dataset de treino
    dataset = datasets.MNIST(root='./data', train=True, download=True, transform=transform)

    # Criar o DataLoader
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers)
    
    return dataloader