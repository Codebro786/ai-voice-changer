# Sets the Windows default playback and recording device by name (all roles: console, multimedia, communications).
# Usage: .\set_default_audio.ps1 -Playback "Headphones" -Recording "Microphone"
param([string]$Playback, [string]$Recording)

Add-Type -TypeDefinition @"
using System;
using System.Runtime.InteropServices;

[ComImport, Guid("870AF99C-171D-4F9E-AF0D-E63DF40C2BC9")] class PolicyConfigClient {}
[Guid("F8679F50-850A-41CF-9C72-430F290290C8"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IPolicyConfig {
    int GetMixFormat(); int GetDeviceFormat(); int ResetDeviceFormat(); int SetDeviceFormat();
    int GetProcessingPeriod(); int SetProcessingPeriod(); int GetShareMode(); int SetShareMode();
    int GetPropertyValue(); int SetPropertyValue();
    [PreserveSig] int SetDefaultEndpoint([MarshalAs(UnmanagedType.LPWStr)] string id, int role);
    int SetEndpointVisibility();
}
[ComImport, Guid("BCDE0395-E52F-467C-8E3D-C4579291692E")] class MMDeviceEnumerator {}
[Guid("A95664D2-9614-4F35-A746-DE8DB63617E6"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDeviceEnumerator {
    int EnumAudioEndpoints(int dataFlow, int mask, out IMMDeviceCollection devices);
}
[Guid("0BD7A1BE-7A1A-44DB-8397-CC5392387B5E"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDeviceCollection { int GetCount(out int n); int Item(int i, out IMMDevice d); }
[Guid("D666063F-1587-4E43-81F1-B948E807363F"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IMMDevice {
    int Activate(); int OpenPropertyStore(int access, out IPropertyStore store);
    int GetId([MarshalAs(UnmanagedType.LPWStr)] out string id);
}
[Guid("886d8eeb-8cf2-4446-8d02-cdba1dbdcf99"), InterfaceType(ComInterfaceType.InterfaceIsIUnknown)]
interface IPropertyStore { int GetCount(); int GetAt(); int GetValue(ref PROPERTYKEY key, out PROPVARIANT v); }
[StructLayout(LayoutKind.Sequential)] public struct PROPERTYKEY { public Guid fmtid; public int pid; }
[StructLayout(LayoutKind.Explicit)] public struct PROPVARIANT { [FieldOffset(0)] public short vt; [FieldOffset(8)] public IntPtr p; }

public static class AudioDefault {
    static string Name(IMMDevice d) {
        IPropertyStore s; d.OpenPropertyStore(0, out s);
        var k = new PROPERTYKEY { fmtid = new Guid("a45c254e-df1c-4efd-8020-67d146a850e0"), pid = 14 };
        PROPVARIANT v; s.GetValue(ref k, out v);
        return Marshal.PtrToStringUni(v.p);
    }
    // flow: 0 = playback, 1 = recording
    public static string Set(int flow, string match) {
        var e = (IMMDeviceEnumerator)new MMDeviceEnumerator();
        IMMDeviceCollection c; e.EnumAudioEndpoints(flow, 1, out c);
        int n; c.GetCount(out n);
        for (int i = 0; i < n; i++) {
            IMMDevice d; c.Item(i, out d);
            string name = Name(d);
            if (name != null && name.IndexOf(match, StringComparison.OrdinalIgnoreCase) >= 0) {
                string id; d.GetId(out id);
                var p = (IPolicyConfig)new PolicyConfigClient();
                for (int role = 0; role < 3; role++) p.SetDefaultEndpoint(id, role);
                return name;
            }
        }
        return null;
    }
}
"@

if ($Playback)  { $r = [AudioDefault]::Set(0, $Playback);  Write-Host "Default playback:  $(if ($r) { $r } else { "no match for '$Playback'" })" }
if ($Recording) { $r = [AudioDefault]::Set(1, $Recording); Write-Host "Default recording: $(if ($r) { $r } else { "no match for '$Recording'" })" }
