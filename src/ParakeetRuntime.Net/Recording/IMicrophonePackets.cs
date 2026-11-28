namespace ParakeetRuntime.Net.Recording;

internal interface IMicrophonePackets : IDisposable
{
    float[]? NextPacket();
}
