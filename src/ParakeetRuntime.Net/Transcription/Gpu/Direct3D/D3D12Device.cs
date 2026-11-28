using System.Runtime.InteropServices;
using static ParakeetRuntime.Net.Transcription.Gpu.Direct3D.D3D12Native;

namespace ParakeetRuntime.Net.Transcription.Gpu.Direct3D;

internal sealed unsafe class D3D12Device : IDisposable
{
    public const long DefaultMinimumMemoryBytes = 900L * 1024 * 1024;
    public const int RootConstantsIndex = 0;
    public const int RootSrvBase = 1;
    public const int RootUavBase = 7;
    public const uint MaxGroupsPerDispatchDimension = 65535u;
    private const int RootConstantCount = 16;
    private const int RootSrvCount = 6;
    private const int RootUavCount = 2;
    private const int RootParameterCount = 9;
    private const int CommandAllocatorCount = 2;
    private const uint SlotsOfTheEncoderDecoderSplit = 2;
    private const int TimedOperationSlots = 4096;

    private nint adapter;
    private nint adapter3;
    private nint device;
    private nint queue;
    private readonly nint[] allocators = new nint[CommandAllocatorCount];
    private readonly ulong[] fenceValueWhenAllocatorIsFree = new ulong[CommandAllocatorCount];
    private int currentAllocator;
    private nint commandList;
    private nint fence;
    private nint fenceEvent;
    private nint rootSignature;
    private nint timestampHeap;
    private ulong fenceValue;
    private bool listOpen;
    private bool disposed;
    private GpuOperationTimes? operationTimes;
    private GpuBuffer? operationTimestampsReadback;
    private readonly List<string> operationsEndingAtSlot = [];

    public string AdapterName { get; }
    public long DedicatedVideoMemoryBytes { get; }
    public long SharedSystemMemoryBytes { get; }
    public ulong TimestampFrequency { get; private set; }
    public bool IsIntegrated { get; }
    public bool HasTimestamps => timestampHeap != 0 && TimestampFrequency > 0;
    public nint CommandList => commandList;
    public nint RootSignature => rootSignature;

    private D3D12Device(AdapterDescription description, bool isIntegrated, nint adapter3, nint device)
    {
        AdapterName = description.Name;
        DedicatedVideoMemoryBytes = description.DedicatedVideoMemoryBytes;
        SharedSystemMemoryBytes = description.SharedSystemMemoryBytes;
        IsIntegrated = isIntegrated;
        this.adapter3 = adapter3;
        this.device = device;
    }

    public static List<GpuAdapterInfo> EnumerateAdapters(long minimumMemoryBytes = DefaultMinimumMemoryBytes)
    {
        var result = new List<GpuAdapterInfo>();
        if (!OperatingSystem.IsWindows() || DxgiFactory.TryCreate() is not { } factory)
            return result;
        using (factory)
        {
            for (uint index = 0; factory.AdapterAt(index) is var candidate && candidate != 0; index++)
                AddDescriptionOf(candidate, minimumMemoryBytes, result);
        }
        return result;
    }

    private static void AddDescriptionOf(nint candidate, long minimumMemoryBytes, List<GpuAdapterInfo> result)
    {
        try
        {
            if (GpuAdapterInfo.Of(candidate, minimumMemoryBytes) is { } info)
                result.Add(info);
        }
        finally
        {
            Release(candidate);
        }
    }

    public static D3D12Device? TryCreate(long minimumMemoryBytes = DefaultMinimumMemoryBytes, string? adapterNameFilter = null, bool integratedGpuAllowed = true)
    {
        if (!OperatingSystem.IsWindows())
            return null;
        try
        {
            return CreateCore(new AdapterChoice(minimumMemoryBytes, adapterNameFilter, integratedGpuAllowed));
        }
        catch
        {
            return null;
        }
    }

    private static D3D12Device? CreateCore(AdapterChoice choice)
    {
        using var factory = DxgiFactory.TryCreate();
        if (factory is null)
            return null;
        for (uint index = 0; factory.AdapterAt(index) is var candidate && candidate != 0; index++)
        {
            var created = TryCreateOnAdapter(candidate, choice);
            if (created is not null)
                return created;
            Release(candidate);
        }
        return null;
    }

    private static D3D12Device? TryCreateOnAdapter(nint candidate, AdapterChoice choice)
    {
        if (!AdapterDescription.TryRead(candidate, out var description) || !choice.Accepts(description))
            return null;
        nint adapter3 = AdapterDescription.Adapter3Of(candidate);
        if (description.AvailableMemoryBytes(adapter3) < choice.MinimumMemoryBytes)
        {
            SafeRelease(ref adapter3);
            return null;
        }
        nint dev = TryCreateDevice(candidate, choice.IntegratedGpuAllowed, out bool isIntegrated);
        if (dev == 0)
        {
            SafeRelease(ref adapter3);
            return null;
        }
        return WithCommandObjects(new D3D12Device(description, isIntegrated, adapter3, dev), candidate);
    }

    private static nint TryCreateDevice(nint candidate, bool integratedGpuAllowed, out bool isIntegrated)
    {
        isIntegrated = false;
        nint dev = 0;
        try
        {
            var devIid = IID_ID3D12Device;
            if (D3D12CreateDevice(candidate, D3D_FEATURE_LEVEL_11_0, &devIid, &dev) < 0 || dev == 0)
                return 0;
            isIntegrated = SharesMemoryWithTheCpu(dev);
            if (isIntegrated && !integratedGpuAllowed)
                SafeRelease(ref dev);
            return dev;
        }
        catch
        {
            SafeRelease(ref dev);
            return 0;
        }
    }

    private static bool SharesMemoryWithTheCpu(nint dev)
    {
        var architecture = new D3D12_FEATURE_DATA_ARCHITECTURE();
        return CheckFeatureSupport(dev, D3D12_FEATURE_ARCHITECTURE, &architecture, (uint)sizeof(D3D12_FEATURE_DATA_ARCHITECTURE)) >= 0
            && architecture.UMA != 0;
    }

    private static D3D12Device? WithCommandObjects(D3D12Device created, nint candidate)
    {
        try
        {
            created.CreateCommandObjects();
        }
        catch
        {
            created.Dispose();
            return null;
        }
        created.adapter = candidate;
        return created;
    }

    private void CreateCommandObjects()
    {
        queue = NewDirectQueue(device);
        for (int i = 0; i < allocators.Length; i++)
            allocators[i] = NewDirectAllocator(device);
        commandList = NewCommandList(device, allocators[0]);
        CheckHr(ListClose(commandList));
        fence = NewFence(device);
        fenceEvent = NewFenceEvent();
        rootSignature = CreateUniversalRootSignature(device);
        (timestampHeap, TimestampFrequency) = NewTimestampHeap(device, queue);
    }

    private static nint NewDirectQueue(nint dev)
    {
        var qDesc = new D3D12_COMMAND_QUEUE_DESC { Type = D3D12_COMMAND_LIST_TYPE_DIRECT };
        var qIid = IID_ID3D12CommandQueue;
        nint q = 0;
        CheckHr(CreateCommandQueue(dev, &qDesc, &qIid, &q));
        return q;
    }

    private static nint NewDirectAllocator(nint dev)
    {
        var allocIid = IID_ID3D12CommandAllocator;
        nint alloc = 0;
        CheckHr(CreateCommandAllocator(dev, D3D12_COMMAND_LIST_TYPE_DIRECT, &allocIid, &alloc));
        return alloc;
    }

    private static nint NewCommandList(nint dev, nint allocator)
    {
        var listIid = IID_ID3D12GraphicsCommandList;
        nint list = 0;
        CheckHr(CreateCommandList(dev, 0, D3D12_COMMAND_LIST_TYPE_DIRECT, allocator, 0, &listIid, &list));
        return list;
    }

    private static nint NewFence(nint dev)
    {
        var fenceIid = IID_ID3D12Fence;
        nint f = 0;
        CheckHr(CreateFence(dev, 0, 0, &fenceIid, &f));
        return f;
    }

    private static nint NewFenceEvent()
    {
        nint ev = CreateEventW(0, 0, 0, 0);
        return ev != 0 ? ev : throw new InvalidOperationException("CreateEventW failed.");
    }

    private static nint CreateUniversalRootSignature(nint dev)
    {
        var parameters = stackalloc D3D12_ROOT_PARAMETER[RootParameterCount];
        parameters[RootConstantsIndex] = new D3D12_ROOT_PARAMETER
        {
            ParameterType = D3D12_ROOT_PARAMETER_TYPE_32BIT_CONSTANTS,
            ShaderRegister = 0,
            RegisterSpace = 0,
            Num32BitValues = RootConstantCount,
            ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL,
        };
        for (uint i = 0; i < RootSrvCount; i++)
            parameters[RootSrvBase + i] = RootDescriptor(D3D12_ROOT_PARAMETER_TYPE_SRV, i);
        for (uint i = 0; i < RootUavCount; i++)
            parameters[RootUavBase + i] = RootDescriptor(D3D12_ROOT_PARAMETER_TYPE_UAV, i);

        var desc = new D3D12_ROOT_SIGNATURE_DESC
        {
            NumParameters = RootParameterCount,
            pParameters = parameters,
            NumStaticSamplers = 0,
            pStaticSamplers = 0,
            Flags = 0,
        };

        nint blob = 0, errBlob = 0;
        try
        {
            CheckHr(D3D12SerializeRootSignature(&desc, D3D_ROOT_SIGNATURE_VERSION_1_0, &blob, &errBlob));
            var rsIid = IID_ID3D12RootSignature;
            nint rs = 0;
            CheckHr(CreateRootSignature(dev, 0, GetBufferPointer(blob), GetBufferSize(blob), &rsIid, &rs));
            return rs;
        }
        finally
        {
            SafeRelease(ref errBlob);
            SafeRelease(ref blob);
        }
    }

    private static D3D12_ROOT_PARAMETER RootDescriptor(uint parameterType, uint shaderRegister) => new()
    {
        ParameterType = parameterType,
        ShaderRegister = shaderRegister,
        RegisterSpace = 0,
        ShaderVisibility = D3D12_SHADER_VISIBILITY_ALL,
    };

    private static (nint Heap, ulong Frequency) NewTimestampHeap(nint dev, nint q)
    {
        var qhDesc = new D3D12_QUERY_HEAP_DESC { Type = D3D12_QUERY_HEAP_TYPE_TIMESTAMP, Count = SlotsOfTheEncoderDecoderSplit + TimedOperationSlots, NodeMask = 0 };
        var qhIid = IID_ID3D12QueryHeap;
        nint heap = 0;
        if (CreateQueryHeap(dev, &qhDesc, &qhIid, &heap) < 0 || heap == 0)
            return (heap, 0);
        ulong frequency = 0;
        if (GetTimestampFrequency(q, &frequency) >= 0 && frequency != 0)
            return (heap, frequency);
        SafeRelease(ref heap);
        return (0, 0);
    }

    public GpuBuffer CreateBuffer(ulong sizeBytes, uint heapType, uint initialState, uint flags = D3D12_RESOURCE_FLAG_NONE)
    {
        ulong aligned = Math.Max(256UL, Align256(sizeBytes));
        var heap = new D3D12_HEAP_PROPERTIES { Type = heapType };
        var desc = new D3D12_RESOURCE_DESC
        {
            Dimension = D3D12_RESOURCE_DIMENSION_BUFFER,
            Alignment = 0,
            Width = aligned,
            Height = 1,
            DepthOrArraySize = 1,
            MipLevels = 1,
            Format = 0,
            SampleDesc = new DXGI_SAMPLE_DESC { Count = 1, Quality = 0 },
            Layout = D3D12_TEXTURE_LAYOUT_ROW_MAJOR,
            Flags = flags,
        };
        var resIid = IID_ID3D12Resource;
        nint res = 0;
        CheckHr(CreateCommittedResource(device, &heap, 0, &desc, initialState, 0, &resIid, &res));
        return new GpuBuffer(res, aligned, initialState);
    }

    public GpuBuffer CreateDefaultBuffer(ulong sizeBytes, bool allowUav = true) =>
        CreateBuffer(sizeBytes, D3D12_HEAP_TYPE_DEFAULT, D3D12_RESOURCE_STATE_COMMON,
            allowUav ? D3D12_RESOURCE_FLAG_ALLOW_UNORDERED_ACCESS : D3D12_RESOURCE_FLAG_NONE);

    public GpuBuffer CreateUploadBuffer(ulong sizeBytes) =>
        CreateBuffer(sizeBytes, D3D12_HEAP_TYPE_UPLOAD, D3D12_RESOURCE_STATE_GENERIC_READ);

    public GpuBuffer CreateReadbackBuffer(ulong sizeBytes) =>
        CreateBuffer(sizeBytes, D3D12_HEAP_TYPE_READBACK, D3D12_RESOURCE_STATE_COPY_DEST);

    public nint EmbeddedPipeline(string shaderFile, string entryPoint) =>
        CreatePipeline(EmbeddedShaders.Bytecode(shaderFile, entryPoint));

    public nint CompilePipeline(string hlslSource, string sourceName, string entryPoint) =>
        CreatePipeline(EmbeddedShaders.CompileToBytecode(hlslSource, sourceName, entryPoint));

    private nint CreatePipeline(byte[] bytecode)
    {
        fixed (byte* pCode = bytecode)
        {
            var psoDesc = new D3D12_COMPUTE_PIPELINE_STATE_DESC
            {
                pRootSignature = rootSignature,
                CS = new D3D12_SHADER_BYTECODE
                {
                    pShaderBytecode = (nint)pCode,
                    BytecodeLength = (nuint)bytecode.Length,
                },
            };
            var psoIid = IID_ID3D12PipelineState;
            nint pso = 0;
            CheckHr(CreateComputePipelineState(device, &psoDesc, &psoIid, &pso));
            return pso;
        }
    }

    public void BeginCommands()
    {
        if (listOpen)
            throw new InvalidOperationException("Command list is already open.");
        int next = (currentAllocator + 1) % allocators.Length;
        WaitFor(fenceValueWhenAllocatorIsFree[next]);
        CheckHr(AllocatorReset(allocators[next]));
        CheckHr(ListReset(commandList, allocators[next], 0));
        currentAllocator = next;
        SetComputeRootSignature(commandList, rootSignature);
        listOpen = true;
        MarkOperationEnd("before the first operation");
    }

    public GpuOperationTimes? TimeEveryOperation()
    {
        if (!HasTimestamps)
            return null;
        operationTimestampsReadback ??= CreateReadbackBuffer(TimedOperationSlots * sizeof(ulong));
        return operationTimes ??= new GpuOperationTimes();
    }

    public void MarkOperationEnd(string operation)
    {
        if (operationTimes is null || !listOpen)
            return;
        if (operationsEndingAtSlot.Count >= TimedOperationSlots)
        {
            operationTimes.MissedOperations++;
            return;
        }
        EndQuery(commandList, timestampHeap, D3D12_QUERY_TYPE_TIMESTAMP, SlotsOfTheEncoderDecoderSplit + (uint)operationsEndingAtSlot.Count);
        operationsEndingAtSlot.Add(operation);
    }

    private void AddTheTimedOperationsOf(string[] operations)
    {
        var ticks = (ulong*)operationTimestampsReadback!.Map(forRead: true);
        try
        {
            for (int slot = 1; slot < operations.Length; slot++)
                operationTimes!.Add(operations[slot], ticks[slot] > ticks[slot - 1] ? (ticks[slot] - ticks[slot - 1]) * 1000.0 / TimestampFrequency : 0);
        }
        finally
        {
            operationTimestampsReadback.Unmap(wasWritten: false);
        }
    }

    public void Transition(GpuBuffer buffer, uint newState)
    {
        if (buffer.CurrentState == newState)
            return;
        var barrier = D3D12_RESOURCE_BARRIER.Transition(buffer.Resource, buffer.CurrentState, newState);
        ResourceBarrier(commandList, 1, &barrier);
        buffer.CurrentState = newState;
    }

    public void ReadyForReading(GpuBuffer buffer) => Transition(buffer, D3D12_RESOURCE_STATE_NON_PIXEL_SHADER_RESOURCE);

    public void ReadyForWriting(GpuBuffer buffer)
    {
        if (buffer.CurrentState == D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
            UavBarrier(buffer);
        else
            Transition(buffer, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
    }

    public void UavBarrier(GpuBuffer? buffer = null)
    {
        var barrier = D3D12_RESOURCE_BARRIER.Uav(buffer?.Resource ?? 0);
        ResourceBarrier(commandList, 1, &barrier);
    }

    public void Barriers(ReadOnlySpan<D3D12_RESOURCE_BARRIER> barriers)
    {
        if (barriers.IsEmpty)
            return;
        fixed (D3D12_RESOURCE_BARRIER* p = barriers)
            ResourceBarrier(commandList, (uint)barriers.Length, p);
    }

    public static bool TryTransition(GpuBuffer buffer, uint newState, out D3D12_RESOURCE_BARRIER barrier)
    {
        if (buffer.CurrentState == newState)
        {
            barrier = default;
            return false;
        }
        barrier = D3D12_RESOURCE_BARRIER.Transition(buffer.Resource, buffer.CurrentState, newState);
        buffer.CurrentState = newState;
        return true;
    }

    public static D3D12_RESOURCE_BARRIER MakeUavBarrierOrTransition(GpuBuffer buffer)
    {
        if (buffer.CurrentState == D3D12_RESOURCE_STATE_UNORDERED_ACCESS)
            return D3D12_RESOURCE_BARRIER.Uav(buffer.Resource);
        var barrier = D3D12_RESOURCE_BARRIER.Transition(buffer.Resource, buffer.CurrentState, D3D12_RESOURCE_STATE_UNORDERED_ACCESS);
        buffer.CurrentState = D3D12_RESOURCE_STATE_UNORDERED_ACCESS;
        return barrier;
    }

    public void WriteTimestamp(uint index)
    {
        if (timestampHeap != 0)
            EndQuery(commandList, timestampHeap, D3D12_QUERY_TYPE_TIMESTAMP, index);
    }

    public void ResolveTimestamps(uint startIndex, uint count, GpuBuffer readbackDest, ulong destByteOffset = 0)
    {
        if (timestampHeap != 0)
            ResolveQueryData(commandList, timestampHeap, D3D12_QUERY_TYPE_TIMESTAMP, startIndex, count, readbackDest.Resource, destByteOffset);
    }

    public void SetPipeline(nint pipeline) => SetPipelineState(commandList, pipeline);

    public void SetRootConstants(ReadOnlySpan<uint> values)
    {
        fixed (uint* p = values)
            SetComputeRoot32BitConstants(commandList, RootConstantsIndex, (uint)values.Length, p, 0);
    }

    public void SetSrv(int slot, GpuBuffer buffer, ulong byteOffset = 0) =>
        SetComputeRootShaderResourceView(commandList, (uint)(RootSrvBase + slot), buffer.GpuAddress + byteOffset);

    public void SetUav(int slot, GpuBuffer buffer, ulong byteOffset = 0) =>
        SetComputeRootUnorderedAccessView(commandList, (uint)(RootUavBase + slot), buffer.GpuAddress + byteOffset);

    public void Dispatch(uint groupsX, uint groupsY = 1) => D3D12Native.Dispatch(commandList, groupsX, groupsY, 1);

    public void DispatchFlattened(ulong groups)
    {
        if (groups == 0)
            return;
        if (groups <= MaxGroupsPerDispatchDimension)
            Dispatch((uint)groups);
        else
            Dispatch(MaxGroupsPerDispatchDimension, (uint)((groups + MaxGroupsPerDispatchDimension - 1) / MaxGroupsPerDispatchDimension));
    }

    public void CopyBuffer(GpuBuffer destination, GpuBuffer source, ulong bytes, ulong destinationOffset = 0) =>
        CopyBufferRegion(commandList, destination.Resource, destinationOffset, source.Resource, 0, bytes);

    public void ExecuteAndWait()
    {
        if (!listOpen)
            return;
        string[]? timedOperations = operationsEndingAtSlot.Count > 1 ? [.. operationsEndingAtSlot] : null;
        if (timedOperations is not null)
            ResolveQueryData(commandList, timestampHeap, D3D12_QUERY_TYPE_TIMESTAMP, SlotsOfTheEncoderDecoderSplit, (uint)timedOperations.Length, operationTimestampsReadback!.Resource, 0);
        WaitFor(Submit());
        if (timedOperations is not null)
            AddTheTimedOperationsOf(timedOperations);
    }

    public ulong Submit()
    {
        if (!listOpen)
            throw new InvalidOperationException("No command list is open.");
        operationsEndingAtSlot.Clear();
        listOpen = false;
        CheckHr(ListClose(commandList));
        nint list = commandList;
        ExecuteCommandLists(queue, 1, &list);
        ulong target = fenceValue + 1;
        CheckHr(Signal(queue, fence, target));
        fenceValue = target;
        fenceValueWhenAllocatorIsFree[currentAllocator] = target;
        return target;
    }

    public void WaitUntilIdle() => WaitFor(fenceValue);

    public void WaitFor(ulong target)
    {
        ulong completed = GetCompletedValue(fence);
        if (completed < target)
            completed = SetEventOnCompletion(fence, target, fenceEvent) >= 0 ? WaitForTheEvent() : PollUntilReached(target);
        ThrowIfDeviceRemoved(completed);
    }

    private ulong WaitForTheEvent()
    {
        uint wait = WaitForSingleObject(fenceEvent, INFINITE);
        if (wait != 0)
            throw new InvalidOperationException($"GPU fence wait failed ({wait}).");
        return GetCompletedValue(fence);
    }

    private ulong PollUntilReached(ulong target)
    {
        ulong completed;
        while ((completed = GetCompletedValue(fence)) < target && GetDeviceRemovedReason(device) >= 0)
            Thread.Sleep(1);
        return completed;
    }

    private void ThrowIfDeviceRemoved(ulong completedFenceValue)
    {
        int removed = GetDeviceRemovedReason(device);
        if (removed < 0)
            Marshal.ThrowExceptionForHR(removed);
        if (completedFenceValue == ulong.MaxValue)
            throw new InvalidOperationException("GPU device was removed during execution.");
    }

    public long QueryVideoMemoryUsageBytes()
    {
        if (adapter3 == 0)
            return 0;
        DXGI_QUERY_VIDEO_MEMORY_INFO info;
        return QueryVideoMemoryInfo(adapter3, 0, DXGI_MEMORY_SEGMENT_GROUP_LOCAL, &info) >= 0
            ? (long)info.CurrentUsage
            : 0;
    }

    public static ulong Align256(ulong bytes) => (bytes + 255UL) & ~255UL;

    private static void CheckHr(int hr)
    {
        if (hr < 0)
            Marshal.ThrowExceptionForHR(hr);
    }

    public void Dispose()
    {
        DisposeCore();
        GC.SuppressFinalize(this);
    }

    ~D3D12Device() => DisposeCore();

    private void DisposeCore()
    {
        if (disposed)
            return;
        disposed = true;
        operationTimestampsReadback?.Dispose();
        if (fenceEvent != 0)
        {
            CloseHandle(fenceEvent);
            fenceEvent = 0;
        }
        SafeRelease(ref timestampHeap);
        SafeRelease(ref rootSignature);
        SafeRelease(ref fence);
        SafeRelease(ref commandList);
        for (int i = 0; i < allocators.Length; i++)
            SafeRelease(ref allocators[i]);
        SafeRelease(ref queue);
        SafeRelease(ref device);
        SafeRelease(ref adapter3);
        SafeRelease(ref adapter);
    }
}
