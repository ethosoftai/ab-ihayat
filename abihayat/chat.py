# -*- coding: utf-8 -*-
"""
abihayat.chat
─────────────
Fine-tune edilmiş modelle sohbet / inference.
"""


def get_response(
    model,
    tokenizer,
    user_msg: str,
    sys_prompt: str = "Sen samimi bir arkadaşsın.",
    max_new_tokens: int = 128,
    temperature: float = 0.5,
    top_p: float = 0.9,
    repetition_penalty: float = 1.2,
) -> str:
    """
    Modelden tek bir yanıt üretir.

    Args:
        model:              Fine-tune edilmiş model.
        tokenizer:          İlgili tokenizer.
        user_msg:           Kullanıcı mesajı.
        sys_prompt:         Sistem komutu.
        max_new_tokens:     Üretilecek maksimum token sayısı.
        temperature:        Yaratıcılık seviyesi (düşük = daha tutarlı).
        top_p:              Nucleus sampling eşiği.
        repetition_penalty: Tekrar cezası.

    Returns:
        Modelin yanıtı (str).
    """
    from unsloth import FastLanguageModel

    FastLanguageModel.for_inference(model)

    messages = [
        {"role": "system", "content": sys_prompt},
        {"role": "user",   "content": user_msg},
    ]

    inputs = tokenizer.apply_chat_template(
        messages,
        tokenize              = True,
        add_generation_prompt = True,
        return_tensors        = "pt",
    ).to("cuda")

    outputs = model.generate(
        input_ids          = inputs,
        max_new_tokens     = max_new_tokens,
        use_cache          = True,
        temperature        = temperature,
        top_p              = top_p,
        repetition_penalty = repetition_penalty,
        eos_token_id       = tokenizer.eos_token_id,
        pad_token_id       = tokenizer.eos_token_id,
    )

    return tokenizer.decode(outputs[0], skip_special_tokens=True)


def interactive_chat(model, tokenizer, sys_prompt: str = "Sen samimi bir arkadaşsın."):
    """
    Terminalde döngüsel sohbet. Çıkmak için 'q' veya Ctrl+C.
    """
    print("\n🤖 abihayat — interaktif mod  (çıkmak için 'q')\n")
    while True:
        try:
            user_input = input("👤 Sen: ").strip()
        except (KeyboardInterrupt, EOFError):
            print("\nGörüşürüz!")
            break

        if user_input.lower() in ("q", "quit", "exit", "çıkış"):
            print("Görüşürüz!")
            break

        if not user_input:
            continue

        response = get_response(model, tokenizer, user_input, sys_prompt)
        print(f"🤖 Model: {response}\n")
