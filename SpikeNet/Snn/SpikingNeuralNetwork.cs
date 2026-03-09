using System;
using System.Collections.Generic;
using System.Linq;
using System.Numerics;

namespace SpikeNet.Snn
{
    public class SpikingNeuralNetwork
    {
        public float WeightChangeRate { get; set; }
        public float TimeStep { get; set; }
        public int SimulationSteps { get; set; } = 100;

        public List<Neuron> NeuronList { get; set; } = new List<Neuron>();
        public List<Synapse> SynapseList { get; set; } = new List<Synapse>();

        public List<Neuron> InputNeurons { get; set; } = new List<Neuron>();
        public List<Neuron> OutputNeurons { get; set; } = new List<Neuron>();

        public SpikingNeuralNetwork(float weightChangeRate, float timeStep)
        {
            WeightChangeRate = weightChangeRate;
            TimeStep = timeStep;
        }

        public void Initialize(int numberOfNeurons, int numberOfInputs, int numberOfOutputs, float connectionRadius, int minConnections, int maxConnections)
        {
            Random random = new Random();
            // Create neurons and place them randomly in 3D space
            for (int i = 0; i < numberOfNeurons; i++)
            {
                Neuron neuron = new Neuron
                {
                    Value = 0,
                    Threshold = 0.4f,  // A fixed threshold for simplicity
                    RefractoryPeriod = 1.0f,  // Example refractory period
                    LastActivationTime = -1.0f,
                    Position = new Vector3(
                        (float)(random.NextDouble() * 10),
                        (float)(random.NextDouble() * 10),
                        (float)(random.NextDouble() * 10)
                    ),
                    InSynapses = new List<Synapse>(),
                    OutSynapses = new List<Synapse>()
                };
                NeuronList.Add(neuron);
            }

            // Assign input and output neurons
            InputNeurons = NeuronList.Take(numberOfInputs).ToList();
            OutputNeurons = NeuronList.Skip(numberOfNeurons - numberOfOutputs).Take(numberOfOutputs).ToList();

            // Connect neurons based on proximity and connection range
            foreach (var neuron in NeuronList)
            {
                var nearbyNeurons = NeuronList
                    .Where(n => n != neuron && Vector3.Distance(n.Position, neuron.Position) <= connectionRadius)
                    .OrderBy(n => random.Next());

                int numConnections = random.Next(minConnections, maxConnections + 1);
                var selectedNeurons = nearbyNeurons.Take(numConnections);

                foreach (var nearbyNeuron in selectedNeurons)
                {
                    Synapse synapse = new Synapse(neuron, nearbyNeuron, (float)(random.NextDouble()));
                    neuron.OutSynapses.Add(synapse);
                    nearbyNeuron.InSynapses.Add(synapse);
                    SynapseList.Add(synapse);
                }
            }
        }

        public void ExecuteStep(float currentTime)
        {
            foreach (var neuron in NeuronList)
            {
                neuron.Execute(currentTime);
            }
        }

        public void Train(float[][] trainingInputs, float[] expectedOutputs, int iterations)
        {
            Random random = new Random();

            for (int i = 0; i < iterations; i++)
            {
                int sampleIndex = random.Next(trainingInputs.Length);
                float[] inputs = trainingInputs[sampleIndex];
                float expectedOutput = expectedOutputs[sampleIndex];

                // Apply inputs
                for (int j = 0; j < inputs.Length; j++)
                {
                    InputNeurons[j].Value = inputs[j];
                }

                // Simulate for a fixed number of time steps
                for (int t = 0; t < SimulationSteps; t++)
                {
                    ExecuteStep(t * TimeStep);
                }

                // Calculate errors and adjust weights for output neurons
                foreach (var outputNeuron in OutputNeurons)
                {
                    float outputValue = outputNeuron.Value;
                    float error = expectedOutput - outputValue;

                    // Adjust weights based on the error
                    foreach (var synapse in outputNeuron.InSynapses)
                    {
                        float weightChange = WeightChangeRate * error * synapse.InNeuron.Value;
                        synapse.Weight += weightChange;
                    }
                }

                // Reset neuron values for the next iteration
                foreach (var neuron in NeuronList)
                {
                    neuron.Value = 0;
                }
            }
        }

        public float[] Predict(float[] inputs)
        {
            //Reset neuron values
            foreach (var neuron in NeuronList)
            {
                neuron.Value = 0;
            }

            // Apply inputs
            for (int i = 0; i < inputs.Length; i++)
            {
                InputNeurons[i].Value = inputs[i];
            }

            // Execute the network for a fixed number of time steps
            for (int t = 0; t < SimulationSteps; t++)
            {
                ExecuteStep(t * TimeStep);
            }

            // Collect the outputs
            return OutputNeurons.Select(neuron => neuron.Value).ToArray();
        }

        public void PrintState()
        {
            Console.WriteLine("Neurons:");
            foreach (var neuron in NeuronList)
            {
                string neuronType = InputNeurons.Contains(neuron) ? "Input" : OutputNeurons.Contains(neuron) ? "Output" : "Normal";
                Console.WriteLine($"Neuron: Type={neuronType}, Value={neuron.Value}, Threshold={neuron.Threshold}, LastActivationTime={neuron.LastActivationTime}");

                Console.WriteLine("  Incoming Synapses:");
                foreach (var synapse in neuron.InSynapses)
                {
                    Console.WriteLine($"    From Neuron: Value={synapse.InNeuron.Value}, Weight={synapse.Weight}");
                }

                Console.WriteLine("  Outgoing Synapses:");
                foreach (var synapse in neuron.OutSynapses)
                {
                    Console.WriteLine($"    To Neuron: Value={synapse.OutNeuron.Value}, Weight={synapse.Weight}");
                }
            }
        }
    }

    public class Neuron
    {
        public float Value { get; set; }
        public float Threshold { get; set; }
        public float RefractoryPeriod { get; set; }
        public float LastActivationTime { get; set; }
        public Vector3 Position { get; set; }

        public List<Synapse> InSynapses { get; set; }
        public List<Synapse> OutSynapses { get; set; }

        public void Execute(float currentTime)
        {
            if (currentTime - LastActivationTime < RefractoryPeriod && LastActivationTime != -1)
            {
                //Console.WriteLine($"Neuron {this.GetHashCode()} is in refractory period.");
                return;
            }

            if (Value > Threshold)
            {
                Console.WriteLine($"Neuron {this.GetHashCode()} spikes at time {currentTime} with value {Value}.");
                LastActivationTime = currentTime;

                foreach (var synapse in OutSynapses)
                {
                    synapse.Propagate();
                }
                Value = 0;  // Reset the neuron's value after it spikes
            }
            else
            {
                Console.WriteLine($"Neuron {this.GetHashCode()} did not spike. Value: {Value}, Threshold: {Threshold}");
            }
        }
    }

    public class Synapse
    {
        public Neuron InNeuron { get; private set; }
        public Neuron OutNeuron { get; private set; }
        public float Weight { get; set; }

        public Synapse(Neuron inNeuron, Neuron outNeuron, float weight)
        {
            InNeuron = inNeuron;
            OutNeuron = outNeuron;
            Weight = weight;
        }

        public void Propagate()
        {
            OutNeuron.Value += InNeuron.Value * Weight;
        }
    }
}