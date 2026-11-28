using System.Runtime.InteropServices;
using ParakeetRuntime.Net.AudioConversion;
using static ParakeetRuntime.Net.Recording.WasapiInterop;

namespace ParakeetRuntime.Net.Recording;

internal sealed unsafe class WasapiCapture : IMicrophonePackets
{
    private const int SharedMode = 0;
    private const uint AutoConvertPcm = 0x80000000, DefaultQualityResampler = 0x08000000, SilentBuffer = 2;
    private const ushort IeeeFloat = 3;
    private const int BytesPerFloatSample = 4;
    private const long OneSecondIn100Nanoseconds = 10_000_000;

    private const int ActivateSlot = 3;
    private const int InitializeSlot = 3, StartSlot = 10, StopSlot = 11, GetServiceSlot = 14;
    private const int GetBufferSlot = 3, ReleaseBufferSlot = 4, GetNextPacketSizeSlot = 5;

    [StructLayout(LayoutKind.Sequential, Pack = 1)]
    private struct WaveFormatEx
    {
        public ushort FormatTag, Channels;
        public uint SamplesPerSec, AvgBytesPerSec;
        public ushort BlockAlign, BitsPerSample, ExtraSize;
    }

    private nint client, capture;

    public static WasapiCapture Open(string? deviceId)
    {
        EnterComApartment();
        var opened = new WasapiCapture();
        try
        {
            opened.Start(deviceId);
            return opened;
        }
        catch
        {
            opened.Dispose();
            throw;
        }
    }

    private void Start(string? deviceId)
    {
        var device = CaptureDevices.Open(deviceId);
        try
        {
            client = Activate(device);
            AskFor16KhzMonoFloat();
            capture = CaptureService();
            Check(((delegate* unmanaged[Stdcall]<nint, int>)VirtualTable(client)[StartSlot])(client), "Starting the microphone");
        }
        finally
        {
            Release(device);
        }
    }

    private static nint Activate(nint device)
    {
        var audioClientInterface = new Guid("1CB9AD4C-DBFA-4C32-B178-C2F568A703B2");
        nint activated;
        Check(((delegate* unmanaged[Stdcall]<nint, Guid*, uint, nint, nint*, int>)VirtualTable(device)[ActivateSlot])(device, &audioClientInterface, ClsCtxAll, 0, &activated), "Activating the microphone");
        return activated;
    }

    private void AskFor16KhzMonoFloat()
    {
        var mono16KhzFloat = new WaveFormatEx
        {
            FormatTag = IeeeFloat,
            Channels = 1,
            SamplesPerSec = Wav.SampleRate,
            AvgBytesPerSec = Wav.SampleRate * BytesPerFloatSample,
            BlockAlign = BytesPerFloatSample,
            BitsPerSample = BytesPerFloatSample * 8,
        };
        Check(((delegate* unmanaged[Stdcall]<nint, int, uint, long, long, WaveFormatEx*, Guid*, int>)VirtualTable(client)[InitializeSlot])(
            client, SharedMode, AutoConvertPcm | DefaultQualityResampler, OneSecondIn100Nanoseconds, 0, &mono16KhzFloat, null), "Asking Windows for 16 kHz mono audio");
    }

    private nint CaptureService()
    {
        var captureClientInterface = new Guid("C8ADBD64-E71E-48A0-A4DE-185C395CD317");
        nint service;
        Check(((delegate* unmanaged[Stdcall]<nint, Guid*, nint*, int>)VirtualTable(client)[GetServiceSlot])(client, &captureClientInterface, &service), "Opening the capture service");
        return service;
    }

    public float[]? NextPacket()
    {
        uint nextPacketFrames;
        Check(((delegate* unmanaged[Stdcall]<nint, uint*, int>)VirtualTable(capture)[GetNextPacketSizeSlot])(capture, &nextPacketFrames), "Reading the microphone");
        if (nextPacketFrames == 0)
            return null;
        byte* data;
        uint frames, flags;
        Check(((delegate* unmanaged[Stdcall]<nint, byte**, uint*, uint*, ulong*, ulong*, int>)VirtualTable(capture)[GetBufferSlot])(capture, &data, &frames, &flags, null, null), "Reading the microphone");
        var packet = (flags & SilentBuffer) != 0 ? new float[frames] : new ReadOnlySpan<float>(data, (int)frames).ToArray();
        Check(((delegate* unmanaged[Stdcall]<nint, uint, int>)VirtualTable(capture)[ReleaseBufferSlot])(capture, frames), "Reading the microphone");
        return packet;
    }

    public void Dispose()
    {
        if (client != 0)
            ((delegate* unmanaged[Stdcall]<nint, int>)VirtualTable(client)[StopSlot])(client);
        Release(capture);
        Release(client);
        capture = client = 0;
        LeaveComApartment();
    }
}
