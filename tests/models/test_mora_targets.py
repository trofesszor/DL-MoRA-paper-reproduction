from src.models.clip import load_clip


model, _, _ = load_clip()

encoders = {
    "vision": model.vision_model.encoder,
    "text": model.text_model.encoder,
}

for name, encoder in encoders.items():
    print(f"\n{name.upper()} ENCODER")

    for index in [10, 11]:
        attention = encoder.layers[index].self_attn

        print(f"\nLayer {index}")

        for projection_name in ["q_proj", "v_proj"]:
            projection = getattr(attention, projection_name)

            print(
                f"{projection_name}: "
                f"in={projection.in_features}, "
                f"out={projection.out_features}, "
                f"weight_shape={tuple(projection.weight.shape)}"
            )

print("\nTrainable CLIP parameters:")
print(
    sum(
        p.numel()
        for p in model.parameters()
        if p.requires_grad
    )
)
