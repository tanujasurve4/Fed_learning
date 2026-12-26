// SPDX-License-Identifier: MIT
pragma solidity ^0.8.20;

// Saves the hash of each hospital update, then verifies it.
contract HashLedger {
    string public appLink = "https://fedlearning-vr6t3jbevaxpc9fbtubeuf.streamlit.app/";
    address public owner = msg.sender;
    mapping(uint => mapping(uint => mapping(string => string))) private hashes;

    event HashSaved(uint run, uint round, string hospital, string hash);

    function saveHash(uint run, uint round, string memory hospital, string memory hash) public {
        require(msg.sender == owner, "Only owner");
        require(bytes(hashes[run][round][hospital]).length == 0, "Already saved");
        hashes[run][round][hospital] = hash;
        emit HashSaved(run, round, hospital, hash);
    }

    function getHash(uint run, uint round, string memory hospital) public view returns (string memory) {
        return hashes[run][round][hospital];
    }

    function verifyHash(uint run, uint round, string memory hospital, string memory hash) public view returns (bool) {
        return keccak256(bytes(hashes[run][round][hospital])) == keccak256(bytes(hash));
    }
}
