using System.Runtime.InteropServices;
using static ParakeetRuntime.Net.Recording.WasapiInterop;

namespace ParakeetRuntime.Net.Recording;

internal static unsafe class CaptureDevices
{
    private const int CaptureFlow = 1, ConsoleRole = 0;
    private const uint ActiveDevices = 1;
    private const int ElementNotFound = unchecked((int)0x80070490);
    private const ushort UnicodeStringVariant = 31;
    private const uint FriendlyNamePropertyId = 14;
    private const string NameWhenWindowsHasNone = "Microphone";

    private const int EnumAudioEndpointsSlot = 3, GetDefaultAudioEndpointSlot = 4, GetDeviceSlot = 5;
    private const int CollectionGetCountSlot = 3, CollectionItemSlot = 4;
    private const int OpenPropertyStoreSlot = 4, GetIdSlot = 5;
    private const int PropertyStoreGetValueSlot = 5;

    [StructLayout(LayoutKind.Sequential)]
    private struct PropertyKey
    {
        public Guid FormatId;
        public uint PropertyId;
    }

    public static IReadOnlyList<MicrophoneDevice> Active()
    {
        nint enumerator = DeviceEnumerator(), collection = 0;
        try
        {
            Check(((delegate* unmanaged[Stdcall]<nint, int, uint, nint*, int>)VirtualTable(enumerator)[EnumAudioEndpointsSlot])(enumerator, CaptureFlow, ActiveDevices, &collection), "Listing microphones");
            uint count;
            Check(((delegate* unmanaged[Stdcall]<nint, uint*, int>)VirtualTable(collection)[CollectionGetCountSlot])(collection, &count), "Counting microphones");
            var devices = new List<MicrophoneDevice>();
            for (uint index = 0; index < count; index++)
                devices.Add(DescribeEntry(collection, index));
            return devices;
        }
        finally
        {
            Release(collection);
            Release(enumerator);
        }
    }

    private static nint DeviceEnumerator()
    {
        var deviceEnumeratorClass = new Guid("BCDE0395-E52F-467C-8E3D-C4579291692E");
        var deviceEnumeratorInterface = new Guid("A95664D2-9614-4F35-A746-DE8DB63617E6");
        nint enumerator;
        Check(CoCreateInstance(&deviceEnumeratorClass, 0, ClsCtxAll, &deviceEnumeratorInterface, &enumerator), "Creating the audio device enumerator");
        return enumerator;
    }

    private static MicrophoneDevice DescribeEntry(nint collection, uint index)
    {
        nint device = 0;
        Check(((delegate* unmanaged[Stdcall]<nint, uint, nint*, int>)VirtualTable(collection)[CollectionItemSlot])(collection, index, &device), "Opening a microphone entry");
        try
        {
            return new MicrophoneDevice(IdOf(device), FriendlyNameOf(device));
        }
        finally
        {
            Release(device);
        }
    }

    private static string IdOf(nint device)
    {
        nint id;
        Check(((delegate* unmanaged[Stdcall]<nint, nint*, int>)VirtualTable(device)[GetIdSlot])(device, &id), "Reading a microphone id");
        try
        {
            return Marshal.PtrToStringUni(id)!;
        }
        finally
        {
            CoTaskMemFree(id);
        }
    }

    private static string FriendlyNameOf(nint device)
    {
        nint properties = 0;
        Check(((delegate* unmanaged[Stdcall]<nint, uint, nint*, int>)VirtualTable(device)[OpenPropertyStoreSlot])(device, 0, &properties), "Opening a microphone's properties");
        try
        {
            return FriendlyNameIn(properties);
        }
        finally
        {
            Release(properties);
        }
    }

    private static string FriendlyNameIn(nint properties)
    {
        var friendlyName = new PropertyKey { FormatId = new Guid("A45C254E-DF1C-4EFD-8020-67D146A850E0"), PropertyId = FriendlyNamePropertyId };
        PropVariant value = default;
        Check(((delegate* unmanaged[Stdcall]<nint, PropertyKey*, PropVariant*, int>)VirtualTable(properties)[PropertyStoreGetValueSlot])(properties, &friendlyName, &value), "Reading a microphone name");
        try
        {
            return value.Type == UnicodeStringVariant ? Marshal.PtrToStringUni(value.Pointer)! : NameWhenWindowsHasNone;
        }
        finally
        {
            PropVariantClear(&value);
        }
    }

    public static nint Open(string? deviceId)
    {
        var enumerator = DeviceEnumerator();
        try
        {
            nint device = 0;
            var found = deviceId is null ? DefaultDevice(enumerator, &device) : DeviceById(enumerator, deviceId, &device);
            if (found < 0)
            {
                Release(device);
                ThrowNotOpened(found, deviceId);
            }
            return device;
        }
        finally
        {
            Release(enumerator);
        }
    }

    private static int DefaultDevice(nint enumerator, nint* device) =>
        ((delegate* unmanaged[Stdcall]<nint, int, int, nint*, int>)VirtualTable(enumerator)[GetDefaultAudioEndpointSlot])(enumerator, CaptureFlow, ConsoleRole, device);

    private static int DeviceById(nint enumerator, string deviceId, nint* device)
    {
        fixed (char* id = deviceId)
            return ((delegate* unmanaged[Stdcall]<nint, char*, nint*, int>)VirtualTable(enumerator)[GetDeviceSlot])(enumerator, id, device);
    }

    private static void ThrowNotOpened(int hresult, string? deviceId)
    {
        if (hresult == ElementNotFound)
            throw new IOException(deviceId is null ? "Windows has no microphone to record from." : "That microphone is no longer connected.");
        Check(hresult, "Opening the microphone");
    }
}
