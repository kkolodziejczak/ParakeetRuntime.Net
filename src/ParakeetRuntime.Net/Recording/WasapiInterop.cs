using System.Runtime.ExceptionServices;
using System.Runtime.InteropServices;

namespace ParakeetRuntime.Net.Recording;

internal static unsafe class WasapiInterop
{
    public const uint ClsCtxAll = 23;
    private const uint MultiThreaded = 0;
    private const int ReleaseSlot = 2;
    private const int AccessDenied = unchecked((int)0x80070005);
    private const int DeviceInvalidated = unchecked((int)0x88890004);

    [DllImport("ole32.dll")]
    private static extern int CoInitializeEx(nint reserved, uint coInit);

    [DllImport("ole32.dll")]
    private static extern void CoUninitialize();

    [DllImport("ole32.dll")]
    public static extern int CoCreateInstance(Guid* clsid, nint outer, uint clsContext, Guid* iid, nint* instance);

    [DllImport("ole32.dll")]
    public static extern void CoTaskMemFree(nint memory);

    [DllImport("ole32.dll")]
    public static extern int PropVariantClear(PropVariant* value);

    [StructLayout(LayoutKind.Sequential)]
    public struct PropVariant
    {
        public ushort Type, Reserved1, Reserved2, Reserved3;
        public nint Pointer;
        public nint Second;
    }

    public static T OnItsOwnComThread<T>(Func<T> work)
    {
        T? result = default;
        ExceptionDispatchInfo? failure = null;
        var thread = new Thread(() =>
        {
            try
            {
                result = InsideComApartment(work);
            }
            catch (Exception exception)
            {
                failure = ExceptionDispatchInfo.Capture(exception);
            }
        });
        thread.Start();
        thread.Join();
        failure?.Throw();
        return result!;
    }

    private static T InsideComApartment<T>(Func<T> work)
    {
        EnterComApartment();
        try
        {
            return work();
        }
        finally
        {
            LeaveComApartment();
        }
    }

    public static void EnterComApartment() => Check(CoInitializeEx(0, MultiThreaded), "Starting COM");

    public static void LeaveComApartment() => CoUninitialize();

    public static nint* VirtualTable(nint comObject) => *(nint**)comObject;

    public static void Release(nint comObject)
    {
        if (comObject != 0)
            ((delegate* unmanaged[Stdcall]<nint, uint>)VirtualTable(comObject)[ReleaseSlot])(comObject);
    }

    public static void Check(int hresult, string what)
    {
        if (hresult >= 0)
            return;
        throw hresult switch
        {
            AccessDenied => new UnauthorizedAccessException(
                "Windows does not let this app use the microphone. Turn on microphone access for desktop apps in Settings > Privacy & security > Microphone."),
            DeviceInvalidated => new IOException("The microphone was unplugged or turned off."),
            _ => new IOException($"{what} failed (0x{hresult:X8}).")
        };
    }
}
