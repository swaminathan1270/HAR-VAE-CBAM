"""
Training loop for the AM-DLFC classifier.
"""

import torch
import torch.nn as nn


def train_model(model, train_loader, val_loader, cfg, device):
    epochs = cfg["model_epochs"] if not cfg["smoke_test"] else cfg["smoke_model_epochs"]
    optim = torch.optim.Adam(model.parameters(), lr=cfg["lr"], weight_decay=1e-4)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optim, mode="max", patience=15, factor=0.5, min_lr=1e-6)
    criterion = nn.CrossEntropyLoss()

    metrics = {"epoch": [], "train_loss": [], "train_acc": [],
               "val_loss": [], "val_acc": []}
    best_acc = -1.0

    print(f"\n{'-'*60}\nTraining AM-DLFC")
    print(f"Parameters: {sum(p.numel() for p in model.parameters()):,}")
    print(f"Epochs: {epochs} | Batch: {cfg['batch_size']} | LR: {cfg['lr']}\n{'-'*60}")

    for epoch in range(1, epochs + 1):
        model.train()
        tl = tc = tt = 0
        for acc, gyro, lbl in train_loader:
            acc, gyro, lbl = acc.to(device), gyro.to(device), lbl.to(device)
            optim.zero_grad()
            out = model(acc, gyro)
            loss = criterion(out, lbl)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optim.step()
            tl += loss.item()
            tc += (out.argmax(1) == lbl).sum().item()
            tt += lbl.size(0)
        train_acc = 100 * tc / tt
        train_loss = tl / len(train_loader)

        model.eval()
        vl = vc = vt = 0
        with torch.no_grad():
            for acc, gyro, lbl in val_loader:
                acc, gyro, lbl = acc.to(device), gyro.to(device), lbl.to(device)
                out = model(acc, gyro)
                loss = criterion(out, lbl)
                vl += loss.item()
                vc += (out.argmax(1) == lbl).sum().item()
                vt += lbl.size(0)
        val_acc = 100 * vc / vt
        val_loss = vl / len(val_loader)
        scheduler.step(val_acc)

        metrics["epoch"].append(epoch)
        metrics["train_loss"].append(train_loss)
        metrics["train_acc"].append(train_acc)
        metrics["val_loss"].append(val_loss)
        metrics["val_acc"].append(val_acc)

        if epoch % max(1, epochs // 10) == 0 or epoch == epochs:
            print(f" [{epoch:>3d}/{epochs}] Train {train_loss:.4f}/{train_acc:.2f}% "
                  f"Val {val_loss:.4f}/{val_acc:.2f}% LR {optim.param_groups[0]['lr']:.2e}")

        if val_acc > best_acc:
            best_acc = val_acc
            torch.save(model.state_dict(), cfg["model_path"])

    print(f"\nBest Val Accuracy: {best_acc:.2f}%")
    return model, metrics
