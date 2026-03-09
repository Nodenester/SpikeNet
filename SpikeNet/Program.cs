using SpikeNet.Snn;

class Program
{
    static void Main(string[] args)
    {
        // Initialize parameters
        int totalNeurons = 20;
        int inputNeuronsCount = 10;
        int outputNeuronsCount = 1;
        float connectionRadius = 5.0f;
        int minConnections = 4;
        int maxConnections = 10;
        float weightChangeRate = 0.1f;
        float timeStep = 0.1f;

        // Create and initialize the spiking neural network
        SpikingNeuralNetwork snn = new SpikingNeuralNetwork(weightChangeRate, timeStep);
        snn.Initialize(totalNeurons, inputNeuronsCount, outputNeuronsCount, connectionRadius, minConnections, maxConnections);

        //snn.PrintState();

        // Example training data (inputs and expected outputs)
        float[][] trainingInputs = new float[][]
        {
            new float[] { 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f },
            new float[] { 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f },
            // Add more training data as needed
        };
        float[] expectedOutputs = new float[] { 1.0f, 0.0f };  // Example expected outputs for the training data

        // Train the network
        int iterations = 100;
        snn.Train(trainingInputs, expectedOutputs, iterations);

        // Test the network with new inputs
        float[] testInputs = new float[] { 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f };
        float[] outputs = snn.Predict(testInputs);

        // Print the predicted outputs
        Console.WriteLine("Predicted Outputs:");
        foreach (var output in outputs)
        {
            Console.WriteLine(output);
        }

        // Print the final state of the network
        snn.PrintState();
    }
}