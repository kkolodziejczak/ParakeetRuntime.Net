using System.Runtime.InteropServices;
using System.Text.Json;

namespace ParakeetRuntime.Net.Acceptance;

internal static class Microphones
{
    private const int Capture = 1;
    private const int ActiveOnly = 1;
    private const int NotFound = unchecked((int)0x80070490);
    private static readonly int[] Roles = [0, 1, 2];

    public static int Hide(string stateFile)
    {
        if (File.Exists(stateFile) && Restore(stateFile) != 0)
            return 1;
        var enumerator = (IMMDeviceEnumerator)new MMDeviceEnumerator();
        var state = new HiddenMicrophones(ActiveCaptureIds(enumerator), Roles.Select(role => DefaultCaptureId(enumerator, role)).ToArray());
        if (state.Hidden.Length == 0)
        {
            Console.WriteLine("Windows has no active microphone to hide.");
            return 1;
        }
        File.WriteAllText($"{stateFile}.new", JsonSerializer.Serialize(state));
        File.Move($"{stateFile}.new", stateFile, overwrite: true);
        var policy = (IPolicyConfig)new PolicyConfigClient();
        var failed = state.Hidden.Count(id => policy.SetEndpointVisibility(id, 0) != 0);
        Console.WriteLine($"Hid {state.Hidden.Length - failed} of {state.Hidden.Length} microphone endpoint(s).");
        return failed == 0 ? 0 : 1;
    }

    public static int Restore(string stateFile)
    {
        if (!File.Exists(stateFile))
            return 0;
        var state = JsonSerializer.Deserialize<HiddenMicrophones>(File.ReadAllText(stateFile))!;
        var policy = (IPolicyConfig)new PolicyConfigClient();
        var failures = state.Hidden.Where(id => policy.SetEndpointVisibility(id, 1) != 0).ToList();
        failures.AddRange(Roles.Where(role => !SetDefault(policy, state.Defaults[role], role)).Select(role => $"default for role {role}"));
        if (failures.Count > 0)
        {
            Console.WriteLine($"Could not restore: {string.Join(", ", failures)}. {stateFile} keeps what to restore.");
            return 1;
        }
        File.Delete(stateFile);
        Console.WriteLine($"Showed {state.Hidden.Length} microphone endpoint(s) again.");
        return 0;
    }

    private static bool SetDefault(IPolicyConfig policy, string? id, int role) => id is null || policy.SetDefaultEndpoint(id, role) == 0;

    private static string[] ActiveCaptureIds(IMMDeviceEnumerator enumerator)
    {
        Marshal.ThrowExceptionForHR(enumerator.EnumAudioEndpoints(Capture, ActiveOnly, out var devices));
        Marshal.ThrowExceptionForHR(devices.GetCount(out var count));
        return Enumerable.Range(0, count).Select(index => IdOf(devices, index)).ToArray();
    }

    private static string IdOf(IMMDeviceCollection devices, int index)
    {
        Marshal.ThrowExceptionForHR(devices.Item(index, out var device));
        Marshal.ThrowExceptionForHR(device.GetId(out var id));
        return id;
    }

    private static string? DefaultCaptureId(IMMDeviceEnumerator enumerator, int role)
    {
        var result = enumerator.GetDefaultAudioEndpoint(Capture, role, out var device);
        if (result == NotFound)
            return null;
        Marshal.ThrowExceptionForHR(result);
        Marshal.ThrowExceptionForHR(device.GetId(out var id));
        return id;
    }

    private sealed record HiddenMicrophones(string[] Hidden, string?[] Defaults);

    [ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")]
    private class MMDeviceEnumerator;

    [ComImport, Guid("870AF99C-171D-4F9E-AF0D-E63DF40C2BC9")]
    private class PolicyConfigClient;

    [ComImport, Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IMMDeviceEnumerator
    {
        [PreserveSig] int EnumAudioEndpoints(int dataFlow, int stateMask, out IMMDeviceCollection devices);
        [PreserveSig] int GetDefaultAudioEndpoint(int dataFlow, int role, out IMMDevice device);
    }

    [ComImport, Guid("0BD7A1BE-7A1A-44DB-8397-CC5392387B5E"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IMMDeviceCollection
    {
        [PreserveSig] int GetCount(out int count);
        [PreserveSig] int Item(int index, out IMMDevice device);
    }

    [ComImport, Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IMMDevice
    {
        [PreserveSig] int Activate(ref Guid interfaceId, int context, IntPtr parameters, out IntPtr activated);
        [PreserveSig] int OpenPropertyStore(int access, out IntPtr properties);
        [PreserveSig] int GetId([MarshalAs(UnmanagedType.LPWStr)] out string id);
    }

    [ComImport, Guid("F8679F50-850A-41CF-9C72-430F290290C8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
    private interface IPolicyConfig
    {
        [PreserveSig] int GetMixFormat(string id, IntPtr format);
        [PreserveSig] int GetDeviceFormat(string id, int useDefault, IntPtr format);
        [PreserveSig] int ResetDeviceFormat(string id);
        [PreserveSig] int SetDeviceFormat(string id, IntPtr endpointFormat, IntPtr mixFormat);
        [PreserveSig] int GetProcessingPeriod(string id, int useDefault, IntPtr defaultPeriod, IntPtr minimumPeriod);
        [PreserveSig] int SetProcessingPeriod(string id, IntPtr period);
        [PreserveSig] int GetShareMode(string id, IntPtr mode);
        [PreserveSig] int SetShareMode(string id, IntPtr mode);
        [PreserveSig] int GetPropertyValue(string id, IntPtr key, IntPtr value);
        [PreserveSig] int SetPropertyValue(string id, IntPtr key, IntPtr value);
        [PreserveSig] int SetDefaultEndpoint([MarshalAs(UnmanagedType.LPWStr)] string id, int role);
        [PreserveSig] int SetEndpointVisibility([MarshalAs(UnmanagedType.LPWStr)] string id, int visible);
    }
}
