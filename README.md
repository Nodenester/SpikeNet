# SpikeNet

> **Archived** -- This project is no longer actively maintained.

A spiking neural network (SNN) implementation in C#. Neurons are placed in 3D space, connected by proximity-based synapses, and communicate through discrete spikes rather than continuous activations. Includes threshold-based firing, refractory periods, weighted synapse propagation, and a simple error-driven training loop.

Built May 2024.

## Tech Stack

- C# / .NET 8.0
- System.Numerics (Vector3 for 3D neuron positioning)
- HelixToolkit.Wpf (3D visualization dependency)

## How It Works

- Neurons are randomly positioned in a 3D volume and connected to nearby neurons within a configurable radius
- Each neuron fires (spikes) when its accumulated value exceeds a threshold, then enters a refractory period
- Spikes propagate through weighted synapses to connected neurons
- Training adjusts synapse weights using the error between predicted and expected outputs
- Prediction runs the network forward for a fixed number of simulation steps and reads output neuron values

## Usage

```
dotnet build
dotnet run
```

## License

MIT
