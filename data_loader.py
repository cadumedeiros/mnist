# data_loader.py

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

def get_dataloader(image_size, batch_size, num_workers):
    
    transform = transforms.Compose([
        transforms.CenterCrop(178),
        transforms.Resize(image_size),
        transforms.ToTensor(),
        transforms.Normalize((0.5, 0.5, 0.5), (0.5, 0.5, 0.5)),
    ])

    # Baixar e carregar o dataset de treino
    # dataset = datasets.CelebA(root='./data', split='train', download=True, transform=transform)

    dataset = datasets.ImageFolder(root='./data/celeba', transform=transform)

    # Criar o DataLoader
    dataloader = DataLoader(dataset, batch_size=batch_size, shuffle=True, num_workers=num_workers, pin_memory=True)
    
    return dataloader