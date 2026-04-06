async function treinarEPrever() {

    const textoStatus = document.getElementById("status");
    const textoResultado = document.getElementById("resultado");

    const quantidade = Number(document.getElementById("quantidade").value);

    textoStatus.innerText = "Status: Treinando a IA...";

    // 1. Criar modelo
    const modelo = tf.sequential();
    modelo.add(tf.layers.dense({
        units: 1,
        inputShape: [1]
    }));

    // 2. Compilar
    modelo.compile({
        loss: 'meanSquaredError',
        optimizer: 'sgd'
    });

    // 3. Dados de treino
    const dadosEntrada = tf.tensor2d([1, 2, 3, 4, 5], [5, 1]);
    const dadosSaida = tf.tensor2d([10, 18, 24, 28, 30], [5, 1]);

    // 4. Treinar
    await modelo.fit(dadosEntrada, dadosSaida, {
        epochs: 200
    });

    textoStatus.innerText = "Status: IA treinada!";

    // 5. Previsão
    const previsao = modelo.predict(
        tf.tensor2d([quantidade], [1, 1])
    );

    const valorPrevisto = previsao.dataSync()[0];

    textoResultado.innerText =
        "Preço previsto: R$ " + valorPrevisto.toFixed(2);
}
