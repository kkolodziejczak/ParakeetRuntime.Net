// Part of ParakeetRuntime.Net; a C# port of NeMo-Speech.cpp (Apache-2.0), see THIRD-PARTY-NOTICES.md.
using System.Runtime.ExceptionServices;
using ParakeetRuntime.Net.Transcription.Cpu.Kernels;
using ParakeetRuntime.Net.Transcription.ModelFile;

namespace ParakeetRuntime.Net.Transcription.Cpu.Encoder;

internal sealed class ConformerEncoder
{
    readonly int width;
    readonly ConformerLayer[] layers;
    readonly EncoderScratch scratch = new();

    private ConformerEncoder(int width, ConformerLayer[] layers) => (this.width, this.layers) = (width, layers);

    public static ConformerEncoder LoadLayersInParallel(string modelPath, ModelShape shape, PositionEncoding positions, Int8Path path)
    {
        var layers = new ConformerLayer[shape.Layers];
        WithTheFirstFailureUnwrapped(() => Parallel.For(0, shape.Layers, new ParallelOptions { MaxDegreeOfParallelism = KernelThreads.Count }, () => new Gguf(modelPath), (i, _, layerReader) =>
        {
            layers[i] = ConformerLayer.Load(layerReader, i, shape, positions, path);
            return layerReader;
        }, layerReader => layerReader.Dispose()));
        return new ConformerEncoder(shape.Width, layers);
    }

    static void WithTheFirstFailureUnwrapped(Action loadInParallel)
    {
        try
        {
            loadInParallel();
        }
        catch (AggregateException failure)
        {
            ExceptionDispatchInfo.Throw(failure.Flatten().InnerExceptions[0]);
        }
    }

    public void Encode(float[] x, int T, StageClock? clock)
    {
        using (scratch.BeginUtterance())
        {
            foreach (var layer in layers)
            {
                scratch.Rewind();
                var next = layer.Apply(x, T, clock);
                Array.Copy(next, x, T * width);
            }
        }
    }

    public void ReleaseScratch() => scratch.Release();
}
