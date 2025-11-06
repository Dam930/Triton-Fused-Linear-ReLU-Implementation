import torch


def test_train():
    from fused_linear_relu.module import FusedLinearReLUModule

    model = FusedLinearReLUModule(in_features=256, out_features=256).to("cuda")
    model.train()

    optimizer = torch.optim.SGD(model.parameters(), lr=0.001)
    criterion = torch.nn.MSELoss()
    x = torch.randn((4, 256), device="cuda")
    target = x * 2 + 20
    target.clamp_(0)
    initial_loss = (criterion(model(x), target)).item()
    for _ in range(100):
        optimizer.zero_grad()
        output = model(x)
        loss = criterion(output, target)
        loss.backward()
        optimizer.step()
    final_loss = (criterion(model(x), target)).item()
    assert final_loss < initial_loss, "Model did not improve"
