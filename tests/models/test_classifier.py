import torch

from src.models.classifier import MultimodalClassifier


def test_classifier():

    classifier = MultimodalClassifier(
        num_classes=101,
        embedding_dim=512,
    )

    image_embeds = torch.randn(4, 512)
    text_embeds = torch.randn(4, 512)

    logits = classifier(
        image_embeds,
        text_embeds,
    )

    assert logits.shape == (4, 101)

    loss = logits.mean()
    loss.backward()

    assert classifier.cls_head.weight.grad is not None

    print("Classifier test successful!")
    print("Output shape:", logits.shape)


if __name__ == "__main__":
    test_classifier()
