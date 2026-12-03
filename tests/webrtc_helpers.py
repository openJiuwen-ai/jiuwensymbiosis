"""Receive-only WebRTC peers shared by CPU and renderer tests."""

import asyncio


def make_video_peer():
    from aiortc import RTCConfiguration, RTCPeerConnection

    return RTCPeerConnection(RTCConfiguration(iceServers=[]))


async def connect_video_peer(peer, service, *, track_timeout):
    from aiortc import RTCSessionDescription

    incoming = asyncio.Queue()
    peer.on("track", incoming.put_nowait)
    peer.addTransceiver("video", direction="recvonly")
    await peer.setLocalDescription(await peer.createOffer())
    answer = await service.offer(peer.localDescription.sdp)
    await peer.setRemoteDescription(RTCSessionDescription(sdp=answer["sdp"], type=answer["type"]))
    track = await asyncio.wait_for(incoming.get(), track_timeout)
    return answer, track
